import torch

def sample_interior_points(N):

    x = torch.rand(N,1)*2 - 1
    t = torch.rand(N,1)

    X = torch.cat([x,t],dim=1)

    X.requires_grad_(True)

    return X

def sample_initial_points(N):

    x = torch.linspace(-1,1,N).view(-1,1)
    t = torch.zeros_like(x)

    X = torch.cat([x,t],dim=1)

    u = -torch.sin(torch.pi*x)

    return X,u

def sample_boundary_points(N):

    t = torch.rand(N,1)

    x_left  = -torch.ones_like(t)
    x_right =  torch.ones_like(t)

    X_left  = torch.cat([x_left,t],dim=1)
    X_right = torch.cat([x_right,t],dim=1)

    return X_left,X_right