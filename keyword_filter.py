# keyword_filter.py
# Implements ultra-fast pre-filtering specifically requested for ScamShield Pipeline

SCAM_KEYWORDS = [
    "OTP", "KYC", "expire", "verify", "urgent", "prize", 
    "lottery", "click", "paytm", "UPI", "Aadhaar", "PAN", 
    "blocked", "suspended", "winner", "claim", "free", "offer", 
    "limited time", "congratulations", "selected", "arrest", 
    "police", "CBI", "TRAI", "win", "reward", "immediately"
]

def analyze_keywords(text: str):
    """
    Very fast string-parsing phase before expensive ML inference.
    Returns:
    - is_resolved (bool): Whether the confidence is high enough to skip GPU.
    - risk_score (int): Pre-determined risk score if resolved.
    - signals (list): The keywords that triggered.
    """
    if not text or len(text.split()) < 3:
        # Message too short to be meaningful
        return True, 0, []

    lower_text = text.lower()
    matches = []
    
    for kw in SCAM_KEYWORDS:
        if kw.lower() in lower_text:
            matches.append(kw)
            
    match_count = len(matches)
    
    # User Requirement: 3+ matches -> immediately return risk_score: 95
    if match_count >= 3:
        return True, 95, matches
        
    # User Requirement: 0 matches -> immediately return risk_score: 5
    if match_count == 0:
        return True, 5, []
        
    # For 1 or 2 matches, it's ambiguous. Send to Model.
    return False, None, matches
