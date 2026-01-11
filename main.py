import cv2
import numpy as np

# Load overlay images
sunglass = cv2.imread("WhatsApp Image 2025-08-10 at 14.11.26_f01447d3.jpg", cv2.IMREAD_UNCHANGED)
mustache = cv2.imread("WhatsApp Image 2025-08-10 at 14.11.26_aadb1e72.jpg", cv2.IMREAD_UNCHANGED)
hat = cv2.imread("WhatsApp Image 2025-08-10 at 14.11.26_a2111f08.jpg", cv2.IMREAD_UNCHANGED)

# Load face detection model
prototxt = "deploy.prototxt"
model = "res10_300x300_ssd_iter_140000.caffemodel"
net = cv2.dnn.readNetFromCaffe(prototxt, model)

def overlay_image(bg, overlay, x, y, w, h):
    """Overlay an image with transparency onto background"""
    overlay_resized = cv2.resize(overlay, (w, h))

    if overlay_resized.shape[2] == 4:  # Has alpha channel
        b, g, r, a = cv2.split(overlay_resized)
        mask = a / 255.0
    else:  # No alpha channel, create mask from brightness
        b, g, r = cv2.split(overlay_resized)
        mask = np.ones(b.shape, dtype=np.float32)

    for c in range(3):
        bg[y:y+h, x:x+w, c] = (1.0 - mask) * bg[y:y+h, x:x+w, c] + mask * overlay_resized[:, :, c]

    return bg

def main():
    """Main function to run AR face filters"""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    print("AR Face Filters - Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        net.setInput(blob)
        detections = net.forward()

        for u in range(detections.shape[2]):
            confidence = detections[0, 0, u, 2]
            if confidence > 0.6:
                box = detections[0, 0, u, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                face_width = endX - startX
                face_height = endY - startY

                # Sunglasses position
                sg_x = startX + int(0.1 * face_width)
                sg_y = startY + int(0.35 * face_height)
                sg_w = int(0.8 * face_width)
                sg_h = int(0.3 * face_height)
                if sg_x > 0 and sg_y > 0 and sg_x + sg_w < w and sg_y + sg_h < h:
                    frame = overlay_image(frame, sunglass, sg_x, sg_y, sg_w, sg_h)

                # Mustache position
                ms_x = startX + int(0.3 * face_width)
                ms_y = startY + int(0.7 * face_height)
                ms_w = int(0.4 * face_width)
                ms_h = int(0.2 * face_height)
                if ms_x > 0 and ms_y > 0 and ms_x + ms_w < w and ms_y + ms_h < h:
                    frame = overlay_image(frame, mustache, ms_x, ms_y, ms_w, ms_h)

                # Hat position
                h_x = startX - int(0.1 * face_width)
                h_y = startY - int(0.8 * face_height)
                h_w = int(1.2 * face_width)
                h_h = int(0.6 * face_height)
                if h_x > 0 and h_y > 0 and h_x + h_w < w and h_y + h_h < h:
                    frame = overlay_image(frame, hat, h_x, h_y, h_w, h_h)

        cv2.imshow("AR filters", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
