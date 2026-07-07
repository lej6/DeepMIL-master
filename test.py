import numpy as np
import torch
from sklearn.metrics import auc, roc_curve, precision_recall_curve, average_precision_score


def test(dataloader, model, args, viz, device, use_proto_score=None):
    """
    Evaluate XD-Violence with features already aggregated by Dataset.

    For 5-crop testing, pass test_0.list to Dataset; dataset_xd.py loads
    matching __0~__4 crop features, averages them, and returns one video
    feature sequence per item.
    """
    with torch.no_grad():
        model.eval()
        pred = torch.zeros(0).to(device)

        for _, input in enumerate(dataloader):
            input = input.to(device)
            logits = model(inputs=input, use_proto_score=use_proto_score)
            scores = logits.view(-1)
            pred = torch.cat((pred, scores))

        gt = np.load(args.gt)
        pred = pred.cpu().detach().numpy()
        pred = np.repeat(pred, 16)

        if len(gt) != len(pred):
            min_len = min(len(gt), len(pred))
            print(
                f"GT and prediction length mismatch: gt={len(gt)}, pred={len(pred)}; "
                f"using first {min_len} frames for evaluation."
            )
            gt = gt[:min_len]
            pred = pred[:min_len]

        fpr, tpr, _ = roc_curve(list(gt), pred)
        rec_auc = auc(fpr, tpr)

        precision, recall, _ = precision_recall_curve(list(gt), pred)
        pr_auc = auc(recall, precision)
        ap = average_precision_score(list(gt), pred)

        np.save('fpr.npy', fpr)
        np.save('tpr.npy', tpr)
        np.save('precision.npy', precision)
        np.save('recall.npy', recall)

        viz.plot_lines('pr_auc', pr_auc)
        viz.plot_lines('auc', rec_auc)
        viz.lines('scores', pred)
        viz.lines('roc', tpr, fpr)

        return rec_auc, pr_auc, ap
