from pathlib import Path

import numpy as np
np.random.seed(10)

import random
random.seed(10)



if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[2] / "data" / "3d_homogeneous_velocity_space_Ar"
    output_path = data_dir / "10000000_points_3d_homogeneous_velocity_space.npy"
    if not output_path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        N = 10000000
        a=np.random.multivariate_normal(mean=[2,0,0],cov=np.eye(3)*0.5,size=[N//2])
        b1=np.random.multivariate_normal(mean=[-1,0,0],cov=np.eye(3),size=[N//2])


        A=np.concatenate((a,b1),axis=1).reshape([-1,3])
        np.save(output_path, A)
