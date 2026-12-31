# AWARESPAN active training scope

**Authority:** owner-provided detection tree (19 December 2026). This is the current scope source of truth.

## Train/implement now — solid branches only

1. **Detection → Person → Aggression.** Recognize observable physical aggression/altercations over time. The available AirTLab labels are violent/non-violent, so they are a *physical-violence proxy*, not a complete aggression label or an inference of anger/intent.
2. **Detection → Person → Weapons.** Detect a generic visible weapon object. The current training sample is one class (`weapon`); it does not distinguish handguns from knives. Keep the deployed gun/knife model separate.
3. **Detection → Animal → Dogs → Angry (threat) / Not angry.** Learn observable threatening behaviour vs reviewed non-threat behaviour. Fear, anxiety, unknown or ambiguous behaviour must abstain; do not force it into “not angry”. Never infer an internal emotional state from facial appearance alone.

## Future only — dashed branches

- Other human threats.
- Other animals.
- Other threats such as fire.

Do not source data, train models, add runtime logic, or mark these as implemented in this phase. Existing taxonomy entries remain placeholders only.

## GUI settings

Settings controls are a separate product backlog item. Any setting exposed in the GUI must be kept consistent in both the web interface and the app. This does not expand the ML scope.

## Guardrails

All new models remain research-only on the standalone AWARESPAN training VM. Do not modify or promote Pi production models without a separate owner decision. No research model may activate a speaker, siren or deterrence action. Require source/license review, group-aware validation, independent evaluation, false-positive analysis and edge-resource checks before promotion.
