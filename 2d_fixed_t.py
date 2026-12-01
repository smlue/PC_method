import numpy as np
import matplotlib.pyplot as plt 

def graph3D(points):       #Points - Nx3 list of floats
    x = []
    y = []
    t = []
    for point in points:
        x.append(point[0])
        y.append(point[1])
        t.append(point[2])
    x = np.array(x)
    y = np.array(y)
    t = np.array(t)
    axs = plt.figure().add_subplot(projection='3d')
    axs.plot(t, x, y, 'o', ms=3)  
    axs.set_xlabel('t - parameter')
    axs.set_ylabel('x')
    axs.set_zlabel('y')
    axs.grid(color = 'grey')
    plt.show()

def graph_norm(points):       #Points - Nx2 list of floats
    t = []
    norms = []
    for point in points:
        norm = np.linalg.norm(np.array([point[0], point[1]]))
        norms.append(norm)
        t.append(point[2])
    t = np.array(t)
    norms = np.array(norms)
    fig, axs = plt.subplots(figsize=(5, 5), layout='constrained') 
    axs.plot(t, norms, 'o', ms=3)  
    axs.set_xlabel('t - parameter')
    axs.set_ylabel('norms')
    axs.grid(color = 'grey')
    plt.show()

'''
all arrays should be returned and inputed as numpy arrays
'''

'''
xk is from R^2, p is from R^2, f is a Lipschitz map from R^, dB is the Bouligand differential
'''
def corrector(f, dB, xk, tk, p=[0.0, 0.0], epsilon: float=1e-9, max_iteration: int=1000):
    m = 0
    ym = xk
    u = tk
    while m < max_iteration:
        res = np.array(f(ym[0], ym[1] , u)) - np.array(p)
        if np.linalg.norm(res) <= epsilon:
            return [ym, True]
        
        dBf = dB(ym[0],ym[1], u)
        dBf_max = max(dBf, key=lambda d: (d[0][0]*d[1][1]-d[1][0]*d[0][1]))     # nejvic regularni bouligand
        Am = np.array([[dBf_max[0][0], dBf_max[0][1]],
                    [dBf_max[1][0], dBf_max[1][1]]])
        
        det = Am[0][0]*Am[1][1]- Am[0][1]*Am[1][0]
        if  abs(det) < epsilon:     
            return [None, False]
        
        ym = (np.array(ym) - np.linalg.solve(Am, res)).tolist()
        m += 1

    if np.linalg.norm(np.array(f(ym[0], ym[1], u)) - np.array(p)) <= epsilon:
        return [ym, True]
    return [None, False]
'''
Here x0 is a 2D vector, and t0 is a scalar, f is from R^3 to R^2
'''
def continuation(f, dB, x0, t0, t_max, step, h_min, tau, r, directions, max_iter=1000, p=[0.0, 0.0], tolerance=1e-9):
    if t_max <= t0:
            raise ValueError('t_max is smaller then t0')
    
    if np.linalg.norm(np.array(f(x0[0], x0[1], t0)) - np.array(p)) > tolerance:
        raise ValueError(f'The poin t ({x0}, {t0}) is not a good inital approximation!')

    mode = 'FOLLOW'
    h = step
    tk = t0
    xk = x0
    solution = [(x0[0], x0[1], t0)]
    while tk < t_max:
    
        fail = True
        while fail:                     
            delta = min(h, t_max-tk)
            u = tk + delta

            #opraveno zde              
            if u <= tk:
                print(f'u = {u}, tk = {tk}, delta = {delta}')   
                raise RuntimeError('Parameter step does not increase t.')
            correction = corrector(
                f, dB, xk , u, p, tolerance, max_iter)
            
            if correction[1]:    
                fail = False
                x_plus = correction[0]
            else:
                u -= delta
                h = delta/2
            if h < h_min:
                print(f'h_min > h={h}!!!')
                raise Exception(
                    '!Method did not converge! Failed by making too small of a steplength!'
                    )
                        
        if mode ==  "FOLLOW":
            for d in directions:
                approx = (np.array(x_plus) + r*np.array(d)).tolist()
                bif_correction = corrector(f, dB, approx, u, p, tolerance, max_iter)
                if not bif_correction[1]:
                    continue
                omega = bif_correction[0]
                if np.linalg.norm(np.array(omega) - np.array(x_plus)) > tau:
                    x_plus = omega
                    mode = 'LEAVE'
                    break

        xk = x_plus
        tk = u
        solution.append((xk[0], xk[1], tk))

    return solution

if __name__ == '__main__':

    def f1(x, y, t):
        return [t-x**2,-y]

    def dBf1(x, y, t):
        return [[[-2*x, 0, 1], 
                 [0, -1, 0]]]
    
    def f2(x, y, t):
        return [x - max(2*x-t,0), y - max(2*y - t**2 - x, 0)]

    def dBf2(x, y, t):
        if 2*x - t == 0 and 2*y - t**2 - x == 0:
            return [[[-1, 0, 1],
                    [1, -1, 2*t]],[[-1, 0, 1],
                                    [0, 1, 0]], [[-1, 0, 1],
                                                [0, 1, 0]], [[1, 0, 0],
                                                            [0, 1, 0]], [[1, 0, 0],
                                                                        [1, -1, 2*t]]]
        if 2*x-t > 0:
            if 2*y - t**2 - x > 0:
                return [[[-1, 0, 1],
                        [1, -1, 2*t]]]
            elif 2*y - t**2 - x == 0:
                return [[[-1, 0, 1],
                        [1, -1, 2*t]], [[-1, 0, 1],
                                        [0, 1, 0]]]
            else:       # 2*y - t**2 - x < 0
                return [[[-1, 0, 1],
                         [0, 1, 0]]]
        elif 2*x - t == 0:
            if 2*y - t**2 - x > 0:
                return [[[-1, 0, 1],
                        [1, -1, 2*t]], [[1, 0, 0],
                                        [1, -1, 2*t]]]
            else:       # 2*y - t**2 - x < 0
                return [[[-1, 0, 1],
                         [0, 1, 0]],[[1, 0, 0],
                                    [0, 1, 0]]]
        else:   # 2*x-t < 0
            if 2*y - t**2 - x > 0:
                return [[[1, 0, 0],
                         [1, -1, 2*t]]]
            elif 2*y - t**2 - x == 0:
                return[[[1, 0, 0],
                         [1, -1, 2*t]], [[1, 0, 0],
                                        [0, 1, 0]]]
            else:       # 2*y - t**2 - x < 0
                return[[[1, 0, 0],
                        [0, 1, 0]]]
            
    points1 = continuation(f2, dBf2, [0 ,0], 0, t_max=5, step=0.01, h_min=1e-7, tau=1e-2, r=0.0, directions=[[1, 0]])
    graph3D(points1)
    graph_norm(points1)

    points2 = continuation(f2, dBf2, [0 ,0], 0, t_max=5, step=0.01, h_min=1e-7, tau=1e-2, r=0.5, directions=[[1, 0]])
    graph3D(points2)
    graph_norm(points2)

    points3 = continuation(f2, dBf2, [0 ,0], 0, t_max=5, step=0.01, h_min=1e-7, tau=1e-2, r=0.5, directions=[[1, 1]])
    graph3D(points3)
    graph_norm(points3)

    points4 = continuation(f2, dBf2, [0 ,0], 0, t_max=5, step=0.01, h_min=1e-7, tau=1e-2, r=0.5, directions=[[-1, 1]])
    graph3D(points4)
    graph_norm(points4)

    '''
    1, setting r = 0.0 we get trivial branch x=0, y=0, t - increases
    2, setting r = 0.5 and directions = [[1, 0]] we get y = 0, x = t
    3, setting r = 0.5 and directions = [[1, 1]] new curve
    4, setting r = 0.5 and directions = [[-1, 1]] new curve, norm graph does not find difference
    '''