These notes come from reading a sample of the real errors in `outputs/misclassified/misclassified.csv`.
The explanations are interpretations, not measured causes.

**1. Neutral is the hard boundary.** 95% of the 3,653 errors involve the Neutral class. Outright
reversals are rare: 113 Negative → Positive and 58 Positive → Negative.

**2. Figurative language.** *"this picture drawn by muhammad ali is KILLING ME"* (labelled Positive,
predicted Negative, 92%). The idiom praises the picture, but its literal words are negative.

**3. Sarcasm and irony.** *"You seriously expect to keep the vaccines cool with a ballpoint pen, a dozen
tins of tuna in brine and no interruptions?"* (Negative → Positive). The complaint is carried by the
absurdity, not by any negative word.

**4. Context outside the tweet.** *"You think Samsung ever figured out why their Galaxy Note 7 batteries
were exploding?"* (Negative → Neutral). It reads as a plain question unless the mocking intent is known.

**5. Mixed emotions.** *"I've been listening to Leonard Cohen nonstop for the past month. Only to find out
he passed literally weeks ago..."* (Positive → Negative). Affection and grief appear together.

**6. Charged topics in factual text.** *"Alt-Right Conference Attendees Openly Use Nazi Salute, Language
During Conference"* (Neutral → Negative). A headline reports an upsetting event without giving an opinion.

**7. Debatable labels.** *"@user perfect @user"* and *"i am so blessed..."* are labelled Neutral, and the
model predicts Positive with 99% confidence. Many readers would agree with the model, so part of the
measured error is annotation ambiguity.

**Confidence is not reliability.** 716 errors (20%) were made with at least 90% confidence.

**Text features.** Error rates are somewhat higher with negation (32.9% vs 29.1%) and with possible
sarcasm cues (36.3% vs 29.7%, only 146 tweets, and cues such as "lol" are a weak signal).

**Class mix differs between splits.** Negative tweets are 16% of training data but 32% of test data.
This probably explains part of the gap between validation (75.2%) and test (70.3%) accuracy.
