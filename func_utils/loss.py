#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  8 11:10:26 2025

@author: hrashi4
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        alpha (Tensor or None): weights per class, shape [num_classes]
        gamma (float): focusing parameter
        reduction (str): 'none', 'mean', or 'sum'
        """
        super(FocalLoss, self).__init__()
        if isinstance(alpha, np.ndarray):  # handle if alpha is mistakenly numpy
            alpha = torch.tensor(alpha, dtype=torch.float32)
        self.alpha = alpha if alpha is None else alpha.float()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        inputs: raw logits [batch_size, num_classes]
        targets: class indices [batch_size]
        """
        if inputs.device != targets.device:
            targets = targets.to(inputs.device)
        if self.alpha is not None and self.alpha.device != inputs.device:
            self.alpha = self.alpha.to(inputs.device)

        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)
        
        targets = targets.view(-1, 1)
        log_p = log_probs.gather(1, targets)
        p = probs.gather(1, targets)

        loss = - (1 - p) ** self.gamma * log_p

        if self.alpha is not None:
            at = self.alpha.gather(0, targets.squeeze())
            loss = loss * at.unsqueeze(1)
        
        # print("log_p:", log_p[:5].view(-1))
        # print("loss:", loss[:5].view(-1))
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss  # shape [batch_size, 1]
    
    
    
    
    