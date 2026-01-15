import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
import tempfile

@dataclass
class SwingFeedback:
    """Container for swing analysis feedback"""
    category: str
    message: str
    severity: str  # 'good', 'warning', 'critical'

class GolfSwingAnalyzer:
    """Analyzes golf swing using pose estimation"""
    
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
    def calculate_angle(self, a: tuple, b: tuple, c: tuple) -> float:
        """Calculate angle between three points"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle
    
    def get_landmark_coords(self, landmarks, landmark_name: str) -> Optional[Tuple[float, float]]:
        """Extract x,y coordinates for a specific landmark"""
        landmark_map = {
            'left_shoulder': self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            'right_shoulder': self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
            'left_elbow': self.mp_pose.PoseLandmark.LEFT_ELBOW,
            'right_elbow': self.mp_pose.PoseLandmark.RIGHT_ELBOW,
            'left_wrist': self.mp_pose.PoseLandmark.LEFT_WRIST,
            'right_wrist': self.mp_pose.PoseLandmark.RIGHT_WRIST,
            'left_hip': self.mp_pose.PoseLandmark.LEFT_HIP,
            'right_hip': self.mp_pose.PoseLandmark.RIGHT_HIP,
            'left_knee': self.mp_pose.PoseLandmark.LEFT_KNEE,
            'right_knee': self.mp_pose.PoseLandmark.RIGHT_KNEE,
            'left_ankle': self.mp_pose.PoseLandmark.LEFT_ANKLE,
            'right_ankle': self.mp_pose.PoseLandmark.RIGHT_ANKLE,
        }
        
        if landmark_name not in landmark_map:
            return None
            
        landmark = landmarks[landmark_map[landmark_name].value]
        return (landmark.x, landmark.y)
    
    def analyze_posture(self, landmarks) -> List[SwingFeedback]:
        """Analyze stance and posture"""
        feedback = []
        
        # Get key points
        left_shoulder = self.get_landmark_coords(landmarks, 'left_shoulder')
        right_shoulder = self.get_landmark_coords(landmarks, 'right_shoulder')
        left_hip = self.get_landmark_coords(landmarks, 'left_hip')
        right_hip = self.get_landmark_coords(landmarks, 'right_hip')
        left_knee = self.get_landmark_coords(landmarks, 'left_knee')
        right_knee = self.get_landmark_coords(landmarks, 'right_knee')
        
        # Check spine angle (hip to shoulder alignment)
        if all([left_shoulder, left_hip, left_knee]):
            spine_angle = self.calculate_angle(left_knee, left_hip, left_shoulder)
            
            if spine_angle < 160:
                feedback.append(SwingFeedback(
                    'Posture',
                    f'Your back is too bent forward (angle: {spine_angle:.1f}°). Stand more upright with a slight forward tilt from the hips.',
                    'critical'
                ))
            elif spine_angle > 175:
                feedback.append(SwingFeedback(
                    'Posture',
                    f'You\'re standing too straight (angle: {spine_angle:.1f}°). Bend slightly forward from your hips.',
                    'warning'
                ))
            else:
                feedback.append(SwingFeedback(
                    'Posture',
                    f'Good spine angle (angle: {spine_angle:.1f}°)!',
                    'good'
                ))
        
        # Check knee bend
        if all([left_hip, left_knee, left_ankle]):
            knee_angle = self.calculate_angle(
                self.get_landmark_coords(landmarks, 'left_hip'),
                self.get_landmark_coords(landmarks, 'left_knee'),
                self.get_landmark_coords(landmarks, 'left_ankle')
            )
            
            if knee_angle > 170:
                feedback.append(SwingFeedback(
                    'Knee Bend',
                    f'Your knees are too straight (angle: {knee_angle:.1f}°). Flex your knees slightly for better balance.',
                    'warning'
                ))
            elif knee_angle < 140:
                feedback.append(SwingFeedback(
                    'Knee Bend',
                    f'You\'re squatting too low (angle: {knee_angle:.1f}°). Stand up a bit more.',
                    'warning'
                ))
            else:
                feedback.append(SwingFeedback(
                    'Knee Bend',
                    f'Good knee flex (angle: {knee_angle:.1f}°)!',
                    'good'
                ))
        
        # Check shoulder alignment (should be roughly level)
        if left_shoulder and right_shoulder:
            shoulder_diff = abs(left_shoulder[1] - right_shoulder[1])
            if shoulder_diff > 0.05:
                feedback.append(SwingFeedback(
                    'Shoulder Alignment',
                    'Your shoulders are tilted. Keep them level during setup.',
                    'warning'
                ))
            else:
                feedback.append(SwingFeedback(
                    'Shoulder Alignment',
                    'Shoulders are level!',
                    'good'
                ))
        
        return feedback
    
    def analyze_arm_position(self, landmarks) -> List[SwingFeedback]:
        """Analyze arm and grip positioning"""
        feedback = []
        
        # Check left arm (for right-handed golfer - lead arm)
        left_shoulder = self.get_landmark_coords(landmarks, 'left_shoulder')
        left_elbow = self.get_landmark_coords(landmarks, 'left_elbow')
        left_wrist = self.get_landmark_coords(landmarks, 'left_wrist')
        
        if all([left_shoulder, left_elbow, left_wrist]):
            arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
            
            if arm_angle < 160:
                feedback.append(SwingFeedback(
                    'Arm Position',
                    f'Your lead arm is too bent (angle: {arm_angle:.1f}°). Keep it straighter for better control.',
                    'warning'
                ))
            else:
                feedback.append(SwingFeedback(
                    'Arm Position',
                    f'Good lead arm extension (angle: {arm_angle:.1f}°)!',
                    'good'
                ))
        
        # Check grip position (wrists should be in front of hips at address)
        left_wrist = self.get_landmark_coords(landmarks, 'left_wrist')
        left_hip = self.get_landmark_coords(landmarks, 'left_hip')
        
        if left_wrist and left_hip:
            # In setup, wrists should be forward of hips (lower x value in camera view)
            if left_wrist[0] > left_hip[0] + 0.1:
                feedback.append(SwingFeedback(
                    'Grip Position',
                    'Your hands are too far behind your hips. Move them forward.',
                    'warning'
                ))
            else:
                feedback.append(SwingFeedback(
                    'Grip Position',
                    'Good hand position relative to hips!',
                    'good'
                ))
        
        return feedback
    
    def analyze_frame(self, frame):
        """Process a single frame and return annotated frame with feedback"""
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = self.pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        feedback = []
        
        if results.pose_landmarks:
            # Draw pose landmarks
            self.mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                connection_drawing_spec=self.mp_drawing.DrawingSpec(color=(255,255,255), thickness=2)
            )
            
            # Analyze swing
            feedback.extend(self.analyze_posture(results.pose_landmarks.landmark))
            feedback.extend(self.analyze_arm_position(results.pose_landmarks.landmark))
        
        return image, feedback

def main():
    st.set_page_config(page_title="Golf Swing Analyzer", page_icon="⛳", layout="wide")
    
    st.title("⛳ Golf Swing Analyzer")
    st.markdown("Upload a video or use your webcam to get real-time feedback on your golf swing!")
    
    # Initialize analyzer
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = GolfSwingAnalyzer()
    
    # Sidebar for settings
    with st.sidebar:
        st.header("Settings")
        input_mode = st.radio("Input Mode", ["Upload Video", "Webcam (Live)"])
        
        st.markdown("---")
        st.markdown("### How to Use")
        st.markdown("""
        1. Position yourself side-on to the camera
        2. Take your golf stance (address position)
        3. Get feedback on your posture and positioning
        
        **Key Points to Check:**
        - Spine angle
        - Knee flex
        - Shoulder alignment
        - Arm position
        - Grip placement
        """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Video Feed")
        frame_placeholder = st.empty()
    
    with col2:
        st.subheader("Real-time Feedback")
        feedback_placeholder = st.empty()
    
    if input_mode == "Upload Video":
        uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'mov', 'avi'])
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            
            cap = cv2.VideoCapture(tfile.name)
            
            stop_button = st.button("Stop Analysis")
            
            while cap.isOpened() and not stop_button:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Analyze frame
                annotated_frame, feedback = st.session_state.analyzer.analyze_frame(frame)
                
                # Display frame
                frame_placeholder.image(annotated_frame, channels="BGR", use_container_width=True)
                
                # Display feedback
                with feedback_placeholder.container():
                    if feedback:
                        for fb in feedback:
                            if fb.severity == 'good':
                                st.success(f"✅ **{fb.category}**: {fb.message}")
                            elif fb.severity == 'warning':
                                st.warning(f"⚠️ **{fb.category}**: {fb.message}")
                            else:
                                st.error(f"❌ **{fb.category}**: {fb.message}")
                    else:
                        st.info("No pose detected. Make sure you're visible in the frame.")
            
            cap.release()
    
    else:  # Webcam mode
        st.info("Webcam mode requires running Streamlit locally. Click 'Start Webcam' below.")
        
        run_webcam = st.checkbox("Start Webcam")
        
        if run_webcam:
            cap = cv2.VideoCapture(0)
            
            while run_webcam:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to access webcam")
                    break
                
                # Analyze frame
                annotated_frame, feedback = st.session_state.analyzer.analyze_frame(frame)
                
                # Display frame
                frame_placeholder.image(annotated_frame, channels="BGR", use_container_width=True)
                
                # Display feedback
                with feedback_placeholder.container():
                    if feedback:
                        for fb in feedback:
                            if fb.severity == 'good':
                                st.success(f"✅ **{fb.category}**: {fb.message}")
                            elif fb.severity == 'warning':
                                st.warning(f"⚠️ **{fb.category}**: {fb.message}")
                            else:
                                st.error(f"❌ **{fb.category}**: {fb.message}")
                    else:
                        st.info("No pose detected. Make sure you're visible in the frame.")
            
            cap.release()

if __name__ == "__main__":
    main()