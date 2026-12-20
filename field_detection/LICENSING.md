# Licensing of the field detector

This module trains and runs the field detector with **Ultralytics YOLO 8.4.250**
under **AGPL-3.0**. Ultralytics states that the training code and the models
produced by it are covered by AGPL-3.0, including models fine-tuned on a custom
dataset.

The project changed its license from PolyForm Noncommercial 1.0.0 to
**AGPL-3.0-or-later** starting with v0.2.0 so that the field detector can be
published and used commercially under AGPL's terms. Third-party datasets and
their sample images keep their own licenses (CC BY 4.0 in the cases used here).

Consequences for redistributing this module or its weights:

- Include the AGPL-3.0 license text and the complete corresponding source;
- Keep copyright and attribution notices, including the Ultralytics and dataset
  notices;
- If you modify it and let users interact with it over a network, offer them
  the corresponding source as required by AGPL section 13;
- Do not add restrictions that conflict with AGPL.

Ultralytics references:

- https://www.ultralytics.com/license
- https://www.ultralytics.com/blog/is-yolo-free-for-commercial-use

The v0.1.0 leaf-only release remains under the license it was published with.
