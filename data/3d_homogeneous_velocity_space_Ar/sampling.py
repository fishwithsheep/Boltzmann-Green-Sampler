import numpy as np
np.random.seed(10)

import random
random.seed(10)

import os


N=5000000
a=np.random.multivariate_normal(mean=[2,0,0],cov=np.eye(3)*0.5,size=[N//2])
b1=np.random.multivariate_normal(mean=[-1,0,0],cov=np.eye(3),size=[N//2])


A=np.concatenate((a,b1),axis=1).reshape([-1,3])

address=f'{N}_points_3d_homogeneous_velocity_space'

if not os.path.exists(address):
    np.save(address,A)
