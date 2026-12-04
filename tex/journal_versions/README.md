# Journal manuscript drafts

These are **four alternative drafts of two papers**, not four independent
papers:

| Study | IEEE Access | Energy and AI |
| --- | --- | --- |
| Analytical reward-timing study | `analytical/ieee_access/` | `analytical/energy_and_ai/` |
| OpenDSS feeder study | `opendss/ieee_access/` | `opendss/energy_and_ai/` |

Each folder contains `manuscript.tex`, the compiled `manuscript.pdf`, the
bibliography, required figures and tables, and the relevant publisher template
files in the complete local package. The public repository omits the IEEE Access
template assets, compiled IEEE Access manuscripts, and submission ZIPs pending
redistribution checks; obtain the official IEEE Access template separately to
rebuild those versions. Inputs are at one folder level. These versions are
separate from the original papers and local benchmark archives. Rebuild a draft
from its folder:

```sh
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

The IEEE Access versions use the journal's May 2026 LaTeX template. The
Energy and AI versions use Elsevier's `elsarticle` preprint template and
numbered bibliography. Elsevier's general LaTeX instructions require source
files to be at one folder level. The Energy and AI-specific author guide could
not be accessed during preparation, so its current requirements and reference
style still need confirmation. The template files originate from:

- [IEEE Access submission guidelines and template](https://ieeeaccess.ieee.org/authors/submission-guidelines/)
- [Elsevier LaTeX instructions and template](https://www.elsevier.com/researcher/author/policies-and-guidelines/latex-instructions)

Each IEEE Access folder has a `submission/` directory containing a
`main_manuscript.zip` with the manuscript source, matching PDF and required
assets, plus a separate `conflict_of_interest.pdf`. The no-conflict statement
also appears in the manuscript. Rebuild the PDF and recreate the archive after
any manuscript or asset edit; use the portal's current instructions for
uploading the manuscript source and PDF.

## Before submission

- **Do not submit alternative versions of the same paper to both journals at
  once.** IEEE Access prohibits concurrent submission elsewhere. The two
  studies also share background and methods: assess their overlap, distinguish
  their contributions, and disclose related submissions as required. IEEE
  Access does not accept multi-part articles.
- Confirm author eligibility, affiliation and corresponding-author details;
  obtain any required contributor permissions. No affiliation has been
  invented. The IEEE drafts contain biography placeholders for both authors, and their
  DOI and volume fields are explicitly marked as unassigned.
- Review the provisional AI-use statements. The authors must confirm all tools,
  versions where available, affected sections, code and figure assistance, and
  the extent of human review. The IEEE drafts include section-level citations
  and an acknowledgment; the Elsevier drafts include a declaration. Complete
  the declarations honestly after reviewing the work and the current policies:
  [IEEE](https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/)
  and [Elsevier](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals).
- Independently verify experimental results, figure provenance, references,
  any 2026 publication details, dissertation attribution, funding and
  competing-interest declarations. The bibliography builds report missing
  page fields for some references; verify the source metadata rather than
  inventing page numbers.
- Resolve code licensing and feeder/profile provenance and redistribution
  rights before sharing or depositing the local benchmark archives. The
  manuscripts do not claim a public release or physical safety validation.
- Verify the current journal-specific submission checklist, file requirements,
  declarations and publication charges. IEEE Access requires matching source
  and PDF files and an author biography. The templates and PDFs here are
  drafts, not proof of editorial compliance or acceptance.
- The IEEE template builds emit header/footer overfull-box warnings and a
  first-page overfull-box warning. Check the complete PDF and publisher proof
  for layout problems; no extracted text was outside the page bounds.
