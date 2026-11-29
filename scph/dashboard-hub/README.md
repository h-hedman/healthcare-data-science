# SCPH dashboard hub

This directory contains the authoritative public source for the shared dashboard hub and its Drafts and Published lists in `healthcare-data-science/scph/dashboard-hub/`. The published site remains in `h-hedman/h-hedman.github.io`; update its corresponding files after changing the source.

| Source in `healthcare-data-science/scph/` | Published file in `h-hedman.github.io` |
| --- | --- |
| `dashboard-hub/index.html` | `scph/index.html` |
| `dashboard-hub/drafts/index.html` | `scph/drafts/index.html` |
| `dashboard-hub/published/index.html` | `scph/published/index.html` |
| `healthy-kids-survey/preview/index.html` | `scph/hkcs/index.html` |
| `healthy-kids-survey/preview/updates/index.html` | `scph/hkcs/updates/index.html` |

The local SCPH workspace is not a Git checkout. Its `dashboard-hub/` and `hkcs/sandbox/` folders are working copies; compare them with the project repository before editing or publishing. `hkcs/sandbox/hub.html` and the former `healthy-kids-survey/preview/hub.html` are compatibility pointers, not editable hub sources.

The Healthy Kids preview is the review location for future dashboard drafts. Until those drafts are ready, it displays the existing Connecting Youth dashboard as a design example.

To add a project, create its approved public page in its own project folder, add an entry to `dashboard-hub/drafts/index.html`, and publish the corresponding files. Add published projects to `dashboard-hub/published/index.html`. Copy an existing list entry: give the main project or dashboard a prominent link, and add relevant support links inside the expandable Related links section. Omit that section if there are no related links. Keep existing URLs stable. Update both source and published copies deliberately; GitHub Pages does not deploy changes from this repository automatically. Avoid repeating the main navigation in a separate sidebar.

The website and both GitHub repositories are public. Do not upload internal notes, transcripts, school data, the project workbook, private stakeholder assessments, credentials, or unapproved results. The Healthy Kids workbook is linked to its existing OneDrive location, not stored on the site; access is controlled by its OneDrive permissions, which the site does not manage. Draft means the project is not finished; it does not mean access is restricted.
