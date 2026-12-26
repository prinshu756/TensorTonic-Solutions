import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """

    '''theta_i = original value 
        theta_dash_i = updated value 
        eta = learning rate
        g = gradient 
        
        so for each value 
        
        theta_updated = theta_i - eta*gradient
        
        for i in range(len(theta_i)):
            delta_lr+= gradient*(theta_i - theta_dash_i)'''
    update = []
    lr_pred = 0.00
    for i in range(len(values)):
        new = values[i] - gradients[i]*learning_rate
        update.append(new)
        lr_pred += gradients[i]*(update[i] - values[i])
    return update , lr_pred
