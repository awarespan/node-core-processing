# AWARESPAN behaviour annotation protocols

Research-only labels describe observable actions, not internal emotions. Person/dog/weapon presence is not itself an aggression or threat label.

## Person: physical aggression

Positive evidence requires a directed physical action or attempted contact over time: striking, kicking, pushing/shoving, grabbing/dragging, hostile grappling, or an unmistakable attack attempt. Record action and target, not presumed motive.

Do not label loud speech, arguing, gestures, facial expression, proximity, running, hurried movement, falling, accidental collision, ordinary sport/play, or mere weapon presence as aggression by itself. Weapon detection is separate evidence.

Use uncertain/abstain for occlusion, ambiguous sport/play, incomplete context, single-frame poses, or unclear targets.

## Dog: threatening vs non-threatening observable behaviour

Do not use “angry” or facial-emotion labels.

- **Threatening display:** directed growl/snarl with visible tension, directed bared teeth, stiff threatening posture toward a target, directed lunge, snap, bite, or attack sequence. Record the observable cue(s) and target.
- **Non-threatening:** relaxed walking/resting, sniffing, eating, exploration, affiliative contact, loose-bodied play, play bows, and neutral interaction without directed threat cues.
- **Uncertain/abstain:** isolated barking, tail movement, running, fear/avoidance, crouching, high arousal, resource proximity, or facial appearance without context. Barking, running, and tail wagging alone are not aggression.

Record audio, visibility/occlusion, posture, vocalization, contact, recipient/target, and pre/post-event context. Separate threatening display from physical contact/attack.

## Dataset and evaluation gates

1. Annotate temporal start/end boundaries, not only image labels. Preserve source clip and subject IDs where lawful and ethical.
2. Split by participant/dog and source event/video before frame extraction. Multiple views of one event stay in one split; no subject overlap across train/validation/test.
3. Keep official test sealed; tune on validation only and report final test once.
4. Use two independent annotators plus adjudication. Target agreement >=0.80 before training; report class-wise agreement and abstention.
5. Keep uncertain as a first-class outcome; report coverage as well as error rates.
6. Keep object detection, tracking and behaviour recognition separate. Never infer aggression from presence or weapon presence.
7. Preserve per-media rights, consent, provenance, attribution and restrictions. Do not train on third-party clips without permission.

## Active scope

Person → physical aggression; Person → weapon presence; Dog → threatening/non-threatening observable behaviour. Other human threats, other animals, fire and other hazards remain future-only. Bus Violence is out of scope. Existing checkpoints are preserved but do not redefine this target.

## Dog-threat video annotation additions

Use observable, timestamped event labels rather than inferred emotions:
- directed_growl, snarl_or_muzzle_wrinkle, stiff_threat_posture, directed_lunge, snap, bite_or_contact_attack.
- defensive_distress_or_appeasement: retreat, hiding, crouching/tucked posture, turning away, avoidance and other de-escalation signals. These are important safety context but are not themselves an aggressive attack.
- neutral_or_affiliative: relaxed posture, ordinary exploration, loose-bodied play, play bows and benign interaction.
- predatory_sequence: separate task label; do not merge with social aggression.
- uncertain_or_unobservable: occluded dog, insufficient temporal context, unclear target or disagreement.

For each event, annotate start/end timestamps, target direction where visually clear, dog identity, source-video identity, visibility/occlusion and annotator confidence. Split by dog identity and source video before training. Audio may corroborate a visual event but growling/barking alone is not a threat verdict.
