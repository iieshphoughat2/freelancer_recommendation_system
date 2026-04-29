# 💼 Freelancer Recommendation System (Collaborative Filtering)

A freelancer recommendation system built **from scratch** using collaborative filtering and gradient descent—without using any pre-built machine learning libraries.

---

## 🚀 Overview

This project implements a **collaborative filtering algorithm** to recommend freelancers to clients based on past ratings.

Instead of relying on libraries like scikit-learn, the system builds everything manually—including the **cost function, gradient computation, and optimization**—to deeply understand how recommendation systems work.

---

## 🧠 Key Concepts Used

* Matrix Factorization
* Collaborative Filtering
* Gradient Descent
* Regularization
* Bias Terms (Client + Freelancer)

---

## ⚙️ Tech Stack

* Python
* NumPy
* Pandas

---

## 📂 Dataset

This project uses custom datasets:

* `freelancer_ratings.csv` → client ratings for freelancers
* `freelancers.csv` → freelancer details

Example format:

**freelancer_ratings.csv**

```
clientId, freelancerId, rating
1, 101, 5
1, 102, 3
```

---

## 🔥 How It Works

1. Convert ratings into a **client–freelancer matrix**
2. Create an **indicator matrix (R)** to track existing ratings
3. Initialize:

   * Client feature matrix (**W**)
   * Freelancer feature matrix (**X**)
   * Bias terms (**b_c, b_f**)
4. Train using **gradient descent**
5. Minimize cost function with regularization
6. Generate predictions:

   ```
   predictions = W · X^T + b_c + b_f
   ```
7. Recommend top freelancers by filtering already rated ones

---

## 📊 Output

The model generates:

* Predicted ratings for all freelancers
* Top recommended freelancers for each client

---

## 🛠️ How to Run

```
pip install numpy pandas
python main.py
```

---

## 📌 Features

* Built completely from scratch (no ML libraries)
* Custom cost function and gradient descent
* Handles sparse data using indicator matrix
* Includes client and freelancer bias terms
* Regularization to prevent overfitting
* Reproducible results using random seed



## 🚀 Future Improvements

* Vectorize computations for faster training
* Integrate deep learning (PyTorch/TensorFlow)
* Build a frontend dashboard
* Deploy as a recommendation API


Built by **Iiesh Phoughat** 🚀
