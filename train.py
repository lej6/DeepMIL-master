import numpy as np
import torch
import torch.nn.functional as F
torch.set_default_tensor_type('torch.FloatTensor')


def smooth(arr, lamda1):
    arr2 = torch.zeros_like(arr)
    arr2[:-1] = arr[1:]
    arr2[-1] = arr[-1]
    loss = torch.sum((arr2-arr)**2)
    return lamda1*loss


def sparsity(arr, lamda2):
    loss = torch.sum(arr)
    return lamda2*loss


def ranking(scores, batch_size):
    loss = torch.tensor(0., requires_grad=True)
    for i in range(batch_size):
        maxn = torch.max(scores[int(i*32):int((i+1)*32)])
        maxa = torch.max(scores[int(i*32+batch_size*32):int((i+1)*32+batch_size*32)])
        tmp = F.relu(1.-maxa+maxn)
        loss = loss + tmp
        loss = loss + smooth(scores[int(i*32+batch_size*32):int((i+1)*32+batch_size*32)],8e-5)
        loss = loss + sparsity(scores[int(i*32+batch_size*32):int((i+1)*32+batch_size*32)], 8e-5)
    return loss / batch_size


def _select_video_values(values, video_index, batch_size, num_segments):
    start = int(video_index * num_segments)
    end = int((video_index + 1) * num_segments)
    return values[start:end]


def _topk_mean(values, reference_scores, k):
    k = min(k, values.numel())
    indices = torch.topk(reference_scores, k=k, largest=True).indices
    return values[indices].mean()


def _bottomk_mean(values, reference_scores, k):
    k = min(k, values.numel())
    indices = torch.topk(reference_scores, k=k, largest=False).indices
    return values[indices].mean()


def prototype_margin_losses(aux, batch_size, num_segments=32, topk=4, bottomk=8, margin=0.2):
    s_n = aux['s_n']
    s_a = aux['s_a']
    s_c = aux['s_c']
    score_ref = aux.get('score_ref', aux.get('base_score'))
    if score_ref is None:
        score_ref = s_a
    score_ref = score_ref.view(-1).detach()

    proto_loss = s_n.new_tensor(0.)
    cf_loss = s_n.new_tensor(0.)

    for i in range(batch_size):
        normal_scores = _select_video_values(score_ref, i, batch_size, num_segments)
        normal_sn = _select_video_values(s_n, i, batch_size, num_segments)
        normal_sa = _select_video_values(s_a, i, batch_size, num_segments)

        abnormal_index = i + batch_size
        abnormal_scores = _select_video_values(score_ref, abnormal_index, batch_size, num_segments)
        abnormal_sn = _select_video_values(s_n, abnormal_index, batch_size, num_segments)
        abnormal_sa = _select_video_values(s_a, abnormal_index, batch_size, num_segments)
        abnormal_sc = _select_video_values(s_c, abnormal_index, batch_size, num_segments)

        normal_bottom_sa = _bottomk_mean(normal_sa, normal_scores, bottomk)
        normal_bottom_sn = _bottomk_mean(normal_sn, normal_scores, bottomk)
        proto_loss = proto_loss + F.relu(margin + normal_bottom_sa - normal_bottom_sn)

        abnormal_top_sn = _topk_mean(abnormal_sn, abnormal_scores, topk)
        abnormal_top_sa = _topk_mean(abnormal_sa, abnormal_scores, topk)
        proto_loss = proto_loss + F.relu(margin + abnormal_top_sn - abnormal_top_sa)

        abnormal_top_sc = _topk_mean(abnormal_sc, abnormal_scores, topk)
        cf_loss = cf_loss + F.relu(margin + abnormal_top_sc - abnormal_top_sa)

        abnormal_bottom_sa = _bottomk_mean(abnormal_sa, abnormal_scores, bottomk)
        abnormal_bottom_sc = _bottomk_mean(abnormal_sc, abnormal_scores, bottomk)
        cf_loss = cf_loss + F.relu(margin + abnormal_bottom_sa - abnormal_bottom_sc)

    return proto_loss / batch_size, cf_loss / batch_size


def train(nloader, aloader, model, batch_size, optimizer, viz, device, args=None, epoch=0):
    with torch.set_grad_enabled(True):
        model.train()
        n_iter = iter(nloader)
        a_iter = iter(aloader)
        num_iter = min(len(nloader), len(aloader))

        for i in range(num_iter):
            ninput = next(n_iter)
            ainput = next(a_iter)

            ninput = ninput.view(batch_size*32,-1)
            ainput = ainput.view(batch_size * 32, -1)
            input = torch.cat((ninput, ainput), 0).to(device)
            score_warmup = getattr(args, 'proto_score_warmup', 0) if args is not None else 0
            use_proto_score = epoch >= score_warmup
            scores, aux = model(input, return_aux=True, use_proto_score=use_proto_score)  # b*32  x 2048
            aux['score_ref'] = aux['base_score'].detach()
            loss = ranking(scores, batch_size)
            proto_loss = scores.new_tensor(0.)
            cf_loss = scores.new_tensor(0.)
            exp_mode = getattr(args, 'exp_mode', 1) if args is not None else 1
            warmup = getattr(args, 'proto_warmup', 0) if args is not None else 0
            if exp_mode >= 3 and epoch >= warmup:
                proto_loss, cf_loss = prototype_margin_losses(
                    aux,
                    batch_size=batch_size,
                    num_segments=32,
                    topk=getattr(args, 'proto_topk', 4),
                    bottomk=getattr(args, 'proto_bottomk', 8),
                    margin=getattr(args, 'proto_margin', 0.2),
                )
                loss = loss + getattr(args, 'proto_weight', 0.05) * proto_loss
                if exp_mode >= 4:
                    loss = loss + getattr(args, 'cf_weight', 0.05) * cf_loss

            if i % 2 == 0:
                viz.plot_lines('loss', loss.item())
                viz.plot_lines('proto_loss', proto_loss.item())
                viz.plot_lines('cf_loss', cf_loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
