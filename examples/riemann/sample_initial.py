from pathlib import Path

import numpy as np
np.random.seed(10)

import random
random.seed(10)



def velocity_Maxwell_sample(N,u,T,a,b):
    N=int(N)
    v=np.random.multivariate_normal(mean=u,cov=np.eye(3)*T,size=N)
    x=np.random.uniform(a,b,size=[N,1])
    return np.concatenate((v,x),axis=1)


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[2] / "data" / "1d3v_nohomogeneous_Riemanm_problem_Maxwell"
    output_path = data_dir / "10000000_points_1d3v_nohomogeneous_Riemann_problem.npy"
    if not output_path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        N = 10000000
        a=velocity_Maxwell_sample(N//(1+1/8),u=[0,0,0],T=1,a=0,b=0.5)
        b=velocity_Maxwell_sample(N-N//(1+1/8),u=[0,0,0],T=0.25,a=0.5,b=1)


        A=np.concatenate((a,b),axis=0)
        np.random.shuffle(A)
        np.save(output_path, A)
