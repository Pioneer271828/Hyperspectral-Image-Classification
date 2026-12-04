# Independent reference eligibility

Freeze this selection before any new predictions. Apply the same decision to each
candidate using catalog metadata, survey methods and authorized inputs. Keep
unknowns unresolved.

1. Match the two product revisions and acquisition dates to the survey footprint.
   Use independently measured or interpreted reference geometry. Require evidence
   for temporal applicability and any known land-cover change.
2. Retain only full common cells whose reference support resolves one predeclared
   class, with the entire 7-by-7 image neighborhood within its frozen spatial role.
   Tree stems, isolated quadrats and subpixel crowns alone do not resolve a
   whole cell. Record class and independent geographic unit denominators before
   scoring. Keep overlapping plots in the same unit.
3. Require both project classes, forest and shrub/herb, and complete provider
   quality, original identities and fixed band support in both instruments.
   Freeze source labels separately and exclude overlapping support and units.
   Keep confirmation labels under independent custodial control until prediction
   digests for both instruments are recorded. Use unit-level uncertainty only
   with at least two units and report individual unit denominators.
4. Keep any cross-site development data under its existing role and semantic
   mapping. Separate parent units, fix all exclusions before viewing predictions,
   and retain device, site and season as joint changes in interpretation.

| Candidate | Primary independent reference | Scope supported or missing |
| --- | --- | --- |
| NIWO | [Niwot Ridge LTER plant cover](https://nwt.lternet.edu/plant-cover) | Permanent alpine plots establish local plant cover. Need geometry and dates tied to full cells of both classes in independent units, plus the authorized native pair. |
| BCI | [ORNL DAAC AVUELO UAV crowns and field identification](https://daac.ornl.gov/AVUELO/guides/TreeCrowns_Species_Panama.html) | Crown polygons and tree identities inform canopy reference; the source does not establish full-cell support for forest and shrub/herb. Overlapping plots cannot be independent. |
| Council | [Publisher's calibration release](https://doi.org/10.5281/zenodo.12708415) | Earlier receipt provides bounded spectral geometry. Need eligible land-cover reference, original QA and C8 spectral support. |

No confirmation label payload is needed to apply these rules.
