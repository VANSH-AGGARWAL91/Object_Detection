import jetson_inference
import jetson_utils
import cv2
import numpy as np
from scipy.spatial import distance as dist

# Load detection model
net = jetson_inference.detectNet("ssd-mobilenet-v2", threshold=0.5)

# Camera (CSI or USB)
camera = jetson_utils.videoSource("csi://0")   # CSI camera
   # change to "video0" if USB
display = jetson_utils.videoOutput("display://0")

trackers = {}
next_object_id = 0
max_distance = 50

def centroid(bbox):
    x, y, w, h = bbox
    return (int(x + w/2), int(y + h/2))

while display.IsStreaming():
    img = camera.Capture()
    detections = net.Detect(img)
    frame = jetson_utils.cudaToNumpy(img)
    human_boxes = []

    for detection in detections:
        if detection.ClassID == 1:  # person
            x1, y1, x2, y2 = map(int, [detection.Left, detection.Top, detection.Right, detection.Bottom])
            human_boxes.append((x1, y1, x2 - x1, y2 - y1))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    curr_centroids = [centroid(box) for box in human_boxes]
    object_ids = list(trackers.keys())
    prev_centroids = [trackers[oid] for oid in object_ids]

    if prev_centroids and curr_centroids:
        D = dist.cdist(prev_centroids, curr_centroids)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        assigned = {}
        for row, col in zip(rows, cols):
            if D[row, col] < max_distance:
                trackers[object_ids[row]] = curr_centroids[col]
                assigned[col] = object_ids[row]
        for i, c in enumerate(curr_centroids):
            if i not in assigned:
                trackers[next_object_id] = c
                next_object_id += 1
    else:
        for c in curr_centroids:
            trackers[next_object_id] = c
            next_object_id += 1

    for oid, c in trackers.items():
        cv2.putText(frame, f"ID {oid}", (c[0], c[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
        cv2.circle(frame, c, 4, (0,255,0), -1)

    jetson_utils.cudaFromNumpy(frame)
    display.Render(img)
