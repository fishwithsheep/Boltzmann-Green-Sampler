from pathlib import Path

import numpy as np
np.random.seed(10)

import random
random.seed(10)



if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[2] / "data" / "3d_homogeneous_velocity_space_no_C0_initial"
    output_path = data_dir / "12000000_points_3d_homogeneous_velocity_space_no_C0_initial.npy"
    if not output_path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        N = 12000000
        a=np.random.multivariate_normal(mean=[0,0,0],cov=np.eye(3),size=[N//3])
        a[:,0]=np.abs(a[:,0])
        a_=np.random.multivariate_normal(mean=[0,0,0],cov=np.eye(3),size=[N//3])
        a_[:,0]=np.abs(a_[:,0])
        b1=np.random.multivariate_normal(mean=[0,0,0],cov=np.diag([4,1,1]),size=[N//3])
        b1[:,0]=-np.abs(b1[:,0])


        A=np.concatenate((a,a_,b1),axis=1).reshape([-1,3])
        np.save(output_path, A)
