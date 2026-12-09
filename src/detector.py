# Letterboxing - resizes and pads image while preserving aspect ratio

import cv2
import numpy as np


def letterbox(image, target_size=(640, 640), color=(114, 114, 114)):
    """Resize and pad image while preserving aspect ratio

    Args:
        image: Input image
        target_size: Desired output size (width, height)
        color: Padding color BGR

    Returns:
        Resized and padded image.
    """
    original_height, original_width = image.shape[:2]
    target_width, target_height = target_size

    # Calculate scaling factor
    s = min(target_width / original_width, target_height / original_height)
    new_width = int(original_width * s)
    new_height = int(original_height * s)

    # Resize the image
    resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    # Create a new image with the target size and fill it with the padding color
    padded_image = cv2.copyMakeBorder(
        resized_image,
        top=(target_height - new_height) // 2,
        bottom=(target_height - new_height + 1) // 2,
        left=(target_width - new_width) // 2,
        right=(target_width - new_width + 1) // 2,
        borderType=cv2.BORDER_CONSTANT,
        value=color
    )

    return padded_image

import onnxruntime as ort

class FaceDetector:

    """
    stride : (8, 16, 32) w SCRFD architecture
    
    Has:
      letterboxing
      std norm with cv2.dnn.blobFromImage
      anchor matching
      5 point landmark decoding and bounding box
      NMS
    """
    def __init__(self, model_path="models/det_500m.onnx", conf_thresh=0.5, nms_thresh=0.4, input_size=(640, 640)):
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.input_size = input_size  # (width, height)
        self.strides = [8, 16, 32]
        self.num_anchors_per_stride = 2  # det_500m uses 2 anchors per cell

        # Initialize ONNX Runtime
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=['CPUExecutionProvider'])
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]
        
        # Precompute anchor priors for current input size
        self.anchors = self._generate_anchors(self.input_size)

    def _generate_anchors(self, target_size):
        """
        Builds spatial grid priors (cx, cy) for each stride pyramid level.
        Each stride cell holds 2 anchor references.
        """
        w, h = target_size
        anchors_list = []
        for stride in self.strides:
            feat_w = int(np.ceil(w / stride))
            feat_h = int(np.ceil(h / stride))
            
            # Grid of center coordinates
            grid_y, grid_x = np.meshgrid(np.arange(feat_h), np.arange(feat_w), indexing='ij')
            grid = np.stack([grid_x, grid_y], axis=-1).astype(np.float32) * stride
            
            # Tile twice for 2 anchors per cell: shape (feat_h * feat_w * 2, 2)
            grid = np.repeat(grid.reshape(-1, 2), self.num_anchors_per_stride, axis=0)
            anchors_list.append(grid)
            
        return anchors_list

    def preprocess(self, img):
        """
        Letterbox pad preserving aspect ratio:
        Returns:
          blob: (1, 3, target_h, target_w) normalized float32
          scale: scaling factor applied
          pad: (pad_left, pad_top)
        """
        ih, iw = img.shape[:2]
        tw, th = self.input_size
        
        scale = min(tw / iw, th / ih)
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        
        # Create blank canvas (value 0 or 127.5 padding)
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        pad_x = (tw - nw) // 2
        pad_y = (th - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        
        # Standard cv2.dnn.blobFromImage equivalent:
        # BGR -> RGB, mean [127.5, 127.5, 127.5], std 128.0 => range [-1.0, 1.0] or [0, 1]
        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 128.0,
            size=(tw, th),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
            crop=False
        )
        return blob, scale, (pad_x, pad_y)

    def decode(self, raw_outputs, scale, pad):
        """
        Decodes raw model tensors (scores, boxes, 5 landmarks) across the 3 strides.
        RetinaFace / SCRFD 9-output format:
          Indices [0, 1, 2] -> Classification Scores (1 per anchor)
          Indices [3, 4, 5] -> Box regressions [dx1, dy1, dx2, dy2] (stride-normalized)
          Indices [6, 7, 8] -> Landmark regressions [lx1, ly1, ..., lx5, ly5]
        """
        pad_x, pad_y = pad
        all_boxes = []
        all_scores = []
        all_kpts = []

        for i, stride in enumerate(self.strides):
            scores = raw_outputs[i]              # shape: (N, 1)
            bbox_deltas = raw_outputs[i + 3]    # shape: (N, 4)
            kpt_deltas = raw_outputs[i + 6]     # shape: (N, 10)
            priors = self.anchors[i]            # shape: (N, 2)

            # Squeeze scores
            scores = scores.flatten()
            mask = scores > self.conf_thresh
            if not np.any(mask):
                continue

            scores = scores[mask]
            bbox_deltas = bbox_deltas[mask] * stride
            kpt_deltas = kpt_deltas[mask] * stride
            priors = priors[mask]

            # Box decoding:
            # bbox_deltas contain distance offsets: [left, top, right, bottom]
            # x1 = cx - left, y1 = cy - top, x2 = cx + right, y2 = cy + bottom
            x1 = priors[:, 0] - bbox_deltas[:, 0]
            y1 = priors[:, 1] - bbox_deltas[:, 1]
            x2 = priors[:, 0] + bbox_deltas[:, 2]
            y2 = priors[:, 1] + bbox_deltas[:, 3]

            # Invert letterbox transform back to original image coordinates:
            x1 = (x1 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            x2 = (x2 - pad_x) / scale
            y2 = (y2 - pad_y) / scale
            boxes = np.stack([x1, y1, x2, y2], axis=-1)

            # Keypoints decoding: 5 landmarks (x, y)
            kpts = np.zeros_like(kpt_deltas)
            for k in range(5):
                # kpt_x = cx + delta_x, kpt_y = cy + delta_y
                kx = priors[:, 0] + kpt_deltas[:, 2 * k]
                ky = priors[:, 1] + kpt_deltas[:, 2 * k + 1]
                kpts[:, 2 * k] = (kx - pad_x) / scale
                kpts[:, 2 * k + 1] = (ky - pad_y) / scale

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_kpts.append(kpts)

        if not all_boxes:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0, 5, 2))

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        kpts = np.concatenate(all_kpts, axis=0).reshape(-1, 5, 2)
        return boxes, scores, kpts

    @staticmethod
    def nms(boxes, scores, iou_thresh):
        """
        Fast vectorized Non-Maximum Suppression (NMS).
        """
        if len(boxes) == 0:
            return []

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (np.maximum(0, x2 - x1)) * (np.maximum(0, y2 - y1))
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h

            ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)
            inds = np.where(ovr <= iou_thresh)[0]
            order = order[inds + 1]

        return keep

    def detect(self, frame):
        """
        Full end-to-end detection on a single frame.
        Returns:
          detections: list of dicts with:
            'box': [x1, y1, x2, y2]
            'score': float confidence
            'landmarks': [(x, y), ...] for 5 points: [Right Eye, Left Eye, Nose, Right Mouth, Left Mouth]
        """
        blob, scale, pad = self.preprocess(frame)
        raw_outputs = self.session.run(self.output_names, {self.input_name: blob})
        
        boxes, scores, kpts = self.decode(raw_outputs, scale, pad)
        if len(boxes) == 0:
            return []

        keep = self.nms(boxes, scores, self.nms_thresh)
        results = []
        for idx in keep:
            results.append({
                'box': boxes[idx].astype(int).tolist(),
                'score': float(scores[idx]),
                'landmarks': kpts[idx].tolist()
            })
        return results

# Verification Routine for Live Camera or Static Image
if __name__ == "__main__":
    # Point this to your downloaded det_500m.onnx
    detector = FaceDetector(model_path="models/det_500m.onnx", conf_thresh=0.5, nms_thresh=0.4)
    
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit.")
    
    # 5 Landmark colors (B, G, R):
    # Right Eye (cyan), Left Eye (cyan), Nose (green), Right Mouth (pink), Left Mouth (pink)
    colors = [(255, 255, 0), (255, 255, 0), (0, 255, 0), (0, 0, 255), (0, 0, 255)]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        faces = detector.detect(frame)

        for face in faces:
            x1, y1, x2, y2 = face['box']
            conf = face['score']
            
            # Draw Face Bounding Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 128), 2)
            cv2.putText(frame, f"Face: {conf:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 128), 2)

            # Draw 5 Keypoints
            for i, (kx, ky) in enumerate(face['landmarks']):
                cv2.circle(frame, (int(kx), int(ky)), 3, colors[i], -1)

        cv2.imshow("Milestone 2 - Face & Landmark Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()