# Generic weapon dataset intake — Open Images V6

Source annotations: Google Open Images V6. Source image records were individually filtered to CC BY 2.0; per-image attribution is retained. Source annotation license: CC BY 4.0.

| Split | Positive images | Verified negatives | Selected |
|---|---:|---:|---:|
| Train | 4,699 | 4,745 | 9,444 |
| Validation | 231 | 141 | 372 |
| Test (held out) | 698 | 403 | 1,101 |

The 8 source labels (Dagger, Handgun, Kitchen knife, Knife, Rifle, Shotgun, Sword, Weapon) map to one generic weapon class. Parent/child overlaps are deduplicated. Negatives require a human-verified absence of the parent Weapon class and no positive child weapon label. Test is reserved for one final evaluation.

The clean v2 build downloads official CVDF S3 pixels, which align directly with the source annotations; the earlier Flickr-derived partial v1 is preserved as an audit trail. Source annotations, individual-license metadata, filtered attribution JSONL and YOLO labels are present. Image acquisition and visual QA are still in progress. This dataset is research-only, non-commercial and not eligible for Pi deployment.
