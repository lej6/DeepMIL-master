import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as torch_init
torch.set_default_tensor_type('torch.FloatTensor')

def weight_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        torch_init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0)

class Model(nn.Module):
    def __init__(self, n_features, args=None):
        super(Model, self).__init__()
        self.exp_mode = getattr(args, 'exp_mode', 1)
        self.proto_alpha = getattr(args, 'proto_alpha', 0.1)
        self.proto_gamma = getattr(args, 'proto_gamma', 0.1)
        self.num_prototypes = getattr(args, 'num_prototypes', 4)
        self.use_proto_score = True
        self.fc1 = nn.Linear(n_features, 512)
        self.fc2 = nn.Linear(512, 32)
        self.fc3 = nn.Linear(32, 1)
        self.normal_proto = nn.Parameter(torch.empty(self.num_prototypes, 512))
        self.anomaly_proto = nn.Parameter(torch.empty(self.num_prototypes, 512))
        self.counter_proto = nn.Parameter(torch.empty(self.num_prototypes, 512))
        self.dropout = nn.Dropout(0.6)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.apply(weight_init)
        torch_init.xavier_uniform_(self.normal_proto)
        torch_init.xavier_uniform_(self.anomaly_proto)
        torch_init.xavier_uniform_(self.counter_proto)

    @staticmethod
    def _max_cosine_similarity(features, prototypes):
        features = F.normalize(features, dim=-1)
        prototypes = F.normalize(prototypes, dim=-1)
        return torch.matmul(features, prototypes.t()).max(dim=-1).values

    def forward(self, inputs, return_aux=False, use_proto_score=None):
        x = self.relu(self.fc1(inputs))
        x = self.dropout(x)
        hidden = x
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        base_logit = self.fc3(x)

        s_n = self._max_cosine_similarity(hidden, self.normal_proto)
        s_a = self._max_cosine_similarity(hidden, self.anomaly_proto)
        s_c = self._max_cosine_similarity(hidden, self.counter_proto)

        if use_proto_score is None:
            use_proto_score = self.use_proto_score

        logit = base_logit
        if use_proto_score and self.exp_mode in (2, 3, 4, 5):
            logit = logit + self.proto_alpha * (s_a - s_n).unsqueeze(-1)
        if use_proto_score and self.exp_mode == 5:
            logit = logit + self.proto_gamma * (s_a - s_c).unsqueeze(-1)

        score = self.sigmoid(logit)

        if not return_aux:
            return score

        aux = {
            'hidden': hidden,
            'base_score': self.sigmoid(base_logit),
            's_n': s_n,
            's_a': s_a,
            's_c': s_c,
        }
        return score, aux
