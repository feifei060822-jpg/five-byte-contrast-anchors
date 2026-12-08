"""Independent full-raster correspondence diagnostic with a geographic search window."""

import cv2
import numpy as np


def keypoints(image):
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(gray)
    sift = cv2.SIFT_create(nfeatures=3000,contrastThreshold=.009,edgeThreshold=10,sigma=1.25)
    points,descriptors = sift.detectAndCompute(enhanced,None)
    xy = np.asarray([point.pt for point in points],dtype=np.float32).reshape(-1,2)
    scale = np.asarray([point.size for point in points],dtype=np.float32)
    if descriptors is None:
        return xy,scale,np.empty((0,128),dtype=np.float32)
    return xy,scale,np.sqrt(descriptors/np.maximum(1.,descriptors.sum(axis=1,keepdims=True)))


def constrained_landmarks(history,current,changed=None,search=16):
    """Return [current x, current y, archive x, archive y] for stable full-image ties."""
    from scipy.spatial import cKDTree

    shape = current.shape[:2]
    archive_xy,archive_scale,archive_descriptor = keypoints(history)
    current_xy,current_scale,current_descriptor = keypoints(current)
    empty = np.empty((0,4),dtype=np.float32)
    if min(len(archive_xy),len(current_xy)) < 2:
        return empty

    def directional(left,left_scale,left_code,right,right_scale,right_code):
        neighborhoods = cKDTree(right).query_ball_point(left,search,p=np.inf)
        links = {}
        for i,neighbors in enumerate(neighborhoods):
            indices = np.asarray(neighbors,dtype=int)
            ratios = right_scale[indices]/left_scale[i]
            indices = indices[(ratios>=.55)&(ratios<=1.8)]
            if len(indices) < 2:
                continue
            difference = right_code[indices]-left_code[i]
            distances = (difference*difference).sum(axis=1)
            order = np.argpartition(distances,1)[:2]
            first,second = order[np.argsort(distances[order])]
            if distances[first] < .39 and distances[first] < .81**2*distances[second]:
                links[i] = indices[first]
        return links

    forward = directional(current_xy,current_scale,current_descriptor,archive_xy,archive_scale,archive_descriptor)
    reverse = directional(archive_xy,archive_scale,archive_descriptor,current_xy,current_scale,current_descriptor)
    pairs = [(i,j) for i,j in forward.items() if reverse.get(j)==i]
    if len(pairs) < 6:
        return empty
    current_ids,history_ids = np.asarray(pairs).T
    a,b = current_xy[current_ids],archive_xy[history_ids]
    # Confirm a spatially coherent cluster while permitting mild affine change.
    matrix, inliers = cv2.estimateAffine2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.50,
                                          maxIters=2500,confidence=.995,refineIters=10)
    if inliers is None or matrix is None or not np.isfinite(matrix).all():
        return empty
    if np.max(np.abs(matrix[:,:2]-np.eye(2))) > .10:
        return empty
    retain = inliers.ravel()!=0
    if changed is not None:
        expanded = cv2.dilate(np.asarray(changed,dtype=np.uint8),np.ones((17,17),dtype=np.uint8))
        x,y = np.rint(a).astype(int).T
        retain &= expanded[np.clip(y,0,shape[0]-1),np.clip(x,0,shape[1]-1)] == 0
    a,b = a[retain],b[retain]
    if len(a) < 6 or np.ptp(a,axis=0).min() < .15*min(shape):
        return empty
    cells = np.floor(a/32).astype(int)
    _,indices = np.unique(cells,axis=0,return_index=True)
    return np.column_stack((a[indices],b[indices]))
