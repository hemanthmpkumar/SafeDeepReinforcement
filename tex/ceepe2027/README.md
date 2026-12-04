# CEEPE 2027 conference drafts

These are separate, shortened conference versions of the analytical and
OpenDSS studies. The journal drafts are unchanged.

- `analytical/manuscript.pdf`: reward timing in the analytical proxy model.
- `opendss/manuscript.pdf`: feeder stress and charging-control diagnostics.
- Each folder contains `manuscript.tex`, its bibliography, figures, tables,
  and the IEEEtran class and bibliography style used to build it.

The [CEEPE 2027 call](https://easychair.org/cfp/CEEPE2027) requests full papers
in English, submitted as PDFs of 5--9 pages. Both drafts are eight US-letter
pages with embedded fonts. The conference supplies a Word template; these
drafts use IEEEtran conference LaTeX as an approximation, not an official
conference LaTeX template. Check the final PDF against the current conference
template and submission portal, including margins, table legibility, and any
PDF validation requirements. Figures and tables use top or bottom placement.

## Rebuild

In either manuscript folder, run:

```sh
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

The build requires a LaTeX installation with the packages used in the source.

## Before submission

- Add verified author affiliations and review authorship and contact details.
- Both authors should verify the AI-use acknowledgment and all manuscript
  content, citations, figures, and tables.
- Data and code are in local benchmark archives, not publicly deposited. Their
  provenance, redistribution terms, and code license remain to be resolved;
  no data DOI has been assigned.
- Do not submit a conference draft while the same work is under consideration
  by another journal or conference. Consider overlap between the two studies
  and disclose any related submissions as required by the organizers.
- Check the current deadline, presentation and registration rules, and the
  conference's final publication and indexing conditions. Acceptance does not
  guarantee indexing.
