import numpy as np 
import pandas as pd 

np.random.seed(42)
df = pd.read_csv("freelancer_ratings.csv")
freelancers = pd.read_csv("freelancers.csv")

Y = df.pivot(index = 'clientId', columns = 'freelancerId', values = 'rating')

Y = Y.fillna(0)

freelancer_ids = Y.columns

Y = Y.to_numpy()

R = (Y != 0).astype(int)

nc, nf = Y.shape 
num_features = 3


def compute_cost(x, Y, w, b_c, b_f, R, lambda_):
    error = 0
    for i in range(nc):
        for j in range(nf):
            if R[i, j] == 1:
                predictions = np.dot(w[i], x[j]) + b_c[i] + b_f[j]
                error += (predictions - Y[i][j])**2


    J = error / 2

    J += (lambda_/ 2) * (np.sum(w**2) + np.sum(x**2) + np.sum(b_c**2) + np.sum(b_f**2))                
    return J

def gradient_descent(x, Y, w, b_c, b_f, lambda_, alpha, num_iters):

    for m in range(num_iters):

        dj_dw = np.zeros(w.shape) 
        dj_dx = np.zeros(x.shape) 
        dj_db_c = np.zeros(nc)
        dj_db_f = np.zeros(nf)

        for i in range(nc):
            for j in range(nf):
                if R[i, j] == 1:
                    error = (np.dot(w[i], x[j]) + b_c[i] + b_f[j] - Y[i][j])

                    dj_dw[i] += error * x[j]
                    dj_dx[j] += error * w[i]
                    dj_db_c[i] += error
                    dj_db_f[j] += error


        dj_dw += lambda_ * w
        dj_dx += lambda_ * x
        dj_db_c += lambda_ * b_c
        dj_db_f += lambda_ * b_f


        w = w - alpha*dj_dw
        x = x - alpha * dj_dx
        b_c = b_c - alpha * dj_db_c
        b_f = b_f - alpha * dj_db_f

        if m % 100 == 0:
            cost = compute_cost(x, Y, w, b_c, b_f, R, lambda_)
            print(f"iteration: {m} cost = {cost}")

    return w , x, b_c, b_f

w = np.random.randn(nc, num_features)
x = np.random.randn(nf, num_features)
b_c = np.zeros(nc)
b_f = np.zeros(nf)

w, x, b_c, b_f = gradient_descent(
    x, Y, w, b_c, b_f,
    lambda_=0.1,
    alpha=0.001,
    num_iters=3000
)

pred = np.dot(w, x.T) + b_c[:,None] + b_f[None,:]

client_id = 0
scores = pred[client_id]

scores[R[client_id]==1] -np.inf


top_recommendations = np.argsort(-scores)[:5] 

recommended_ids = freelancer_ids[top_recommendations]

print(freelancers[freelancers['freelancerId'].isin(recommended_ids)])


                 




