# -*- coding: utf-8 -*-
"""
Created on Mon Aug 27 09:23:03 2018

@author: JingGroup
"""
try:
    import visdom
except Exception:
    visdom = None
import numpy as np


class Visualizer(object):
    def __init__(self, env='default', enabled=False, **kwargs):
        self.index = {}
        self.enabled = enabled and visdom is not None
        self.vis = visdom.Visdom(env=env, **kwargs) if self.enabled else None

    def plot_lines(self, name, y, **kwargs):
        if not self.enabled:
            return
        x = self.index.get(name, 0)
        self.vis.line(Y=np.array([y]), X=np.array([x]),
                      win=str(name),
                      opts=dict(title=name),
                      update=None if x == 0 else 'append',
                      **kwargs
                      )
        self.index[name] = x + 1

    def disp_image(self, name, img):
        if not self.enabled:
            return
        self.vis.image(img=img, win=name, opts=dict(title=name))

    def lines(self, name, line, X=None):
        if not self.enabled:
            return
        if X is None:
            self.vis.line(Y=line, win=name)
        else:
            self.vis.line(X=X, Y=line, win=name)

    def scatter(self, name, data):
        if not self.enabled:
            return
        self.vis.scatter(X=data, win=name)

def process_feat(feat, length):
    new_feat = np.zeros((length, feat.shape[1])).astype(np.float32)
    r = np.linspace(0, len(feat), length+1, dtype=int)
    for i in range(length):
        if r[i]!=r[i+1]:
            new_feat[i,:] = np.mean(feat[r[i]:r[i+1],:], 0)
        else:
            new_feat[i,:] = feat[r[i],:]
    return new_feat

