# FAQ — Future Health Trajectory

**Is this a diagnostic or medical device?**  
No. It’s a motivational visualization to help people imagine their future health. Always discuss with your doctor.

**What data do you use?**  
For the hackathon: one optional photo, age, sex, BMI, ethnicity, and a condition focus. No real EHR or wearables; those are planned for later.

**How is the “future” image generated?**  
MVP uses placeholder/demo images. The pipeline is designed to plug in identity-preserving image models (e.g. SDXL + InstantID) conditioned on prognosis “visual deltas” (e.g. weight change, aging).

**How is risk calculated?**  
A rule-based prognosis module uses published risk factors (BMI, age, sex) and ethnicity-adjusted multipliers from literature (Framingham, Look AHEAD, NHANES, MASALA). Interpretable and citable.

**What about bias and fairness?**  
We use ethnicity-adjusted literature where possible and acknowledge limits of training data. This is a demo; production would need broader validation and fairness audits.

**What if the live demo fails?**  
We have pre-generated placeholder images and a backup screen recording. Judges can still see the flow and the two paths.

**Privacy?**  
Photos and form data are processed in memory for the demo. We don’t store or train on user data. Production would require consent and clear data policies.

**What’s next after the hackathon?**  
Short video (3–5 s), more conditions, wearables integration, and optional EHR pilot with clinician review.
