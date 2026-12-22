import numpy as np

def cosine_similarity(matA,matB):
    return (np.dot(matA,matB)/(np.linalg.norm(matA)*np.linalg.norm(matB)))
