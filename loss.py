import torch
import torch.nn as nn

def dice_loss(pred, target, smooth = 1.):
    # S'assure que les tenseurs sont contigus en mémoire pour des opérations efficaces
    pred = pred.contiguous()
    target = target.contiguous()    

    # Calcule l'intersection entre la prédiction et la vérité terrain : (pred * target) fait un AND pixel par pixel
    intersection = (pred * target).sum(dim=2).sum(dim=2)
    
    # Calcule la perte Dice : 1 - [(2 * |X ∩ Y| + smooth) / (|X| + |Y| + smooth)]
    # où |X| = somme des prédictions, |Y| = somme des vérités terrain, le coefficient 2 au numérateur vient de la formule standard du Dice
    loss = (1 - ((2. * intersection + smooth) / (pred.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth)))
    
    # Retourne la moyenne de la perte sur tout le batch et toutes les classes
    return loss.mean()
