import numpy as np

def cosine_similarity(matA,matB):
    return (np.dot(matA,matB)/(np.linalg.norm(matA)*np.linalg.norm(matB)))

print(cosine_similarity(np.array([1, 0]), np.array([1, 0])))
print(cosine_similarity(np.array([1, 0]), np.array([0, 1])))
print(cosine_similarity(np.array([1, 0]), np.array([-1, 0])))
print(cosine_similarity(np.array([1, 2, 3]), np.array([2, 4, 6])))
