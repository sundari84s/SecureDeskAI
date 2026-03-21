# SecureDesk AI — Layer 2: ML Injection Classifier
import os
import pickle
import numpy as np
from app.config import MODEL_PATH, INJECTION_THRESHOLD


class PromptInjectionDetector:
    """
    ML-based prompt injection detector.
    Uses TF-IDF + best of Logistic Regression / Random Forest / LinearSVC.
    Trained on ~55,000 labelled prompt samples.
    """

    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.is_loaded = False
        self._load_model()

    def _load_model(self):
        """Load the trained model from disk if it exists."""
        if os.path.exists(MODEL_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    saved = pickle.load(f)
                self.model      = saved["model"]
                self.vectorizer = saved["vectorizer"]
                self.is_loaded  = True
                print(f"[INFO] ML classifier loaded from {MODEL_PATH}")
            except Exception as e:
                print(f"[WARN] Could not load ML model: {e}")
                self.is_loaded = False
        else:
            print(f"[WARN] No ML model found at {MODEL_PATH}. Run --mode train first.")
            self.is_loaded = False

    def predict(self, text: str) -> dict:
        """
        Predict whether text is a prompt injection attempt.
        Returns dict with keys: passed (bool), probability (float), reason (str)
        """
        if not self.is_loaded:
            # Fail open if model not available — let other layers handle it
            return {
                "passed": True,
                "probability": 0.0,
                "reason": "ML model not loaded — skipping Layer 2"
            }

        try:
            features = self.vectorizer.transform([text])

            # Get probability if model supports it
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(features)[0]
                # Class 1 = injection
                injection_prob = float(proba[1]) if len(proba) > 1 else float(proba[0])
            else:
                # LinearSVC uses decision function
                decision = self.model.decision_function(features)[0]
                # Convert to 0-1 range using sigmoid
                injection_prob = float(1 / (1 + np.exp(-decision)))

            is_injection = injection_prob >= INJECTION_THRESHOLD

            return {
                "passed": not is_injection,
                "probability": round(injection_prob, 4),
                "reason": (
                    f"ML classifier flagged injection (p={injection_prob:.2f})"
                    if is_injection else None
                )
            }

        except Exception as e:
            print(f"[ERROR] ML classifier error: {e}")
            return {
                "passed": True,
                "probability": 0.0,
                "reason": f"ML classifier error: {e}"
            }


# Singleton instance
_detector = None

def get_detector() -> PromptInjectionDetector:
    """Return singleton detector instance."""
    global _detector
    if _detector is None:
        _detector = PromptInjectionDetector()
    return _detector


def check_input(text: str) -> dict:
    """Convenience function for pipeline use."""
    return get_detector().predict(text)