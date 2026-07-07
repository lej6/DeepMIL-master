import argparse

parser = argparse.ArgumentParser(description='WSAD')
parser.add_argument('--feat-extractor', default='c3d', choices=['i3d', 'c3d'])
parser.add_argument('--feature-size', type=int, default=4096, help='size of feature (default: 2048)')
parser.add_argument('--modality', default='RGB', help='the type of the input, RGB,AUDIO, or MIX')
parser.add_argument('--rgb-list', default='list/ucf-c3d.list', help='list of rgb features ')
parser.add_argument('--test-rgb-list', default='list/ucf-c3d-test.list', help='list of test rgb features ')
parser.add_argument(
    '--crop-mode',
    default='5crop',
    choices=['0crop', '5crop'],
    help='feature crop mode: 0crop loads list paths directly; 5crop averages crop-0..4 when the path is a crop-0 anchor',
)
parser.add_argument('--gt', default='list/gt-ucf.npy', help='file of ground truth ')
parser.add_argument('--gpus', default=1, type=int, choices=[0, 1], help='gpus')
parser.add_argument('--lr', type=float, default=0.00005, help='learning rate (default: 0.0001)')
parser.add_argument('--batch-size', type=int, default=32, help='number of instances in a batch of data (default: 16)')
parser.add_argument('--workers', default=0, type=int, help='number of workers in dataloader')
parser.add_argument('--model-name', default='deepmil', help='name to save model')
parser.add_argument('--pretrained-ckpt', default=None, help='ckpt for pretrained model')

parser.add_argument('--num-classes', type=int, default=1, help='number of class')
parser.add_argument('--dataset-name', default='UCF-Crime', help='dataset to train on (default: )')
parser.add_argument('--plot-freq', type=int, default=10, help='frequency of plotting (default: 10)')
parser.add_argument('--max-epoch', type=int, default=50, help='maximum iteration to train (default: 100)')
parser.add_argument('--exp-mode', type=int, default=1, choices=[1, 2, 3, 4, 5],
                    help='1=DeepMIL, 2=free Pn/Pa score, 3=+prototype margin, 4=+counterfactual margin, 5=+Pc score')
parser.add_argument('--num-prototypes', type=int, default=4, help='number of prototypes per prototype bank')
parser.add_argument('--proto-margin', type=float, default=0.2, help='prototype margin')
parser.add_argument('--proto-weight', type=float, default=0.05, help='weight for normal/anomaly prototype margin')
parser.add_argument('--cf-weight', type=float, default=0.05, help='weight for counterfactual prototype margin')
parser.add_argument('--proto-topk', type=int, default=4, help='top-k snippets selected from abnormal videos')
parser.add_argument('--proto-bottomk', type=int, default=8, help='bottom-k snippets selected as normal/background')
parser.add_argument('--proto-alpha', type=float, default=0.1, help='logit weight for anomaly-normal prototype score')
parser.add_argument('--proto-gamma', type=float, default=0.1, help='logit weight for anomaly-counterfactual prototype score')
parser.add_argument('--proto-warmup', type=int, default=0, help='epochs before enabling prototype margin losses')
parser.add_argument('--proto-score-warmup', type=int, default=0, help='epochs before enabling prototype score fusion')
