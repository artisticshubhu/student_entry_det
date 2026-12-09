"""
Camera output for latest image input with a class implementation

Camera() creates an object where one can get:
    - source: self.source
    - frame: self.frame       frame is the latest image input captured from the camera
    - running: self.running   indicates if the camera is currently capturing frames

functions the object can call:
    - start(): starts the camera capture in a background thread
    - get_lframe(): returns the latest frame captured by the camera
    - stop(): stops the camera capture and releases source

"""
import threading
import time
import cv2
from detector import letterbox


class Camera:
    def __init__(self, source=0):
        self.source = cv2.VideoCapture(source)
        self.frame = None
        self.running = False
        self._thread = None

    def start(self):
        """Starts background frame capture and exits immediately"""
        if self.running or not self.source.isOpened():
            return
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        """Run until 'self.running' becomes False, then finish"""
        while self.running:
            ret, frame = self.source.read()
            if ret:
                self.frame = frame
            time.sleep(0.03) 

    def get_lframe(self):
        """Return the latest frame"""
        return self.frame

    def stop(self):
        """Stop the background thread and releases source"""
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    cam = Camera(source=0)
    cam.start()

    for _ in range(1000):  # example main-thread loop
        frame = cam.get_lframe()
        if frame is not None:
            frame = letterbox(frame, )
            cv2.imshow("Frame", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        time.sleep(0.02)

    cam.stop()