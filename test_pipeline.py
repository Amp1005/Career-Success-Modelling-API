#!/usr/bin/env python
"""Test script to verify the complete prediction pipeline works"""

import sys
from app.models.schemas import StudentInput
from app.ml.pipeline import build_features
from app.ml.predictor import predict_placement_probs, predict_salary, compute_risk_score
from app.ml.explainer import get_top_risk_drivers, build_risk_summary
from app.utils.recommender import get_recommendations

# Test data
student = StudentInput(
    course_type="Engineering",
    cgpa=7.8,
    academic_consistency=0.3,
    internship_months=6.0,
    internship_employer_type=2,
    skill_certifications=3,
    institute_tier="Tier2",
    historic_placement_rate_3m=0.55,
    historic_placement_rate_6m=0.80,
    historic_placement_rate_12m=0.92,
    historic_avg_salary=600000,
    placement_cell_activity=0.7,
    recruiter_participation=0.6,
    field_job_demand_score=0.75,
    region_job_density=0.6,
    sector_hiring_trend=0.4,
    macro_economic_score=0.65,
    job_portal_activity=0.5,
    interview_pipeline_progress=0.3,
    resume_updated_recently=1
)

try:
    print("✓ Building features...")
    features = build_features(student)
    print(f"✓ Features shape: {features.shape}")
    
    print("✓ Predicting placement probabilities...")
    probs = predict_placement_probs(features)
    print(f"✓ Placement probs: {probs}")
    
    print("✓ Predicting salary...")
    salary = predict_salary(features)
    print(f"✓ Salary: {salary}")
    
    print("✓ Computing risk score...")
    risk = compute_risk_score(probs)
    print(f"✓ Risk: {risk}")
    
    print("✓ Getting risk drivers...")
    drivers = get_top_risk_drivers(features)
    print(f"✓ Drivers: {drivers}")
    
    print("✓ Building risk summary...")
    summary = build_risk_summary(drivers, risk)
    print(f"✓ Summary: {summary}")
    
    print("✓ Getting recommendations...")
    actions = get_recommendations(student, risk, drivers)
    print(f"✓ Actions: {len(actions)} recommendations")
    for action in actions:
        print(f"  - {action}")
    
    print("\n✅ PIPELINE TEST SUCCESSFUL!")
    sys.exit(0)
except Exception as e:
    print(f"\n❌ Pipeline error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
