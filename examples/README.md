# Examples

| Folder | Task | Contents |
| --- | --- | --- |
| [`cofold`](cofold) | Co-folding inference | basic and multi-entity inputs, precomputed MSA / template / RNA MSA inputs, and PDB/CIF files for `opendde json`; see [`cofold/README.md`](cofold/README.md) |
| [`constraint`](constraint) | Native distance-constraint conditioning (`opendde_v2`) | site and pair `distance_constraint` inputs with precomputed MSAs (`example_constraint_msa.json`); see [`docs/constraints.md`](../docs/constraints.md) |
| [`tfg`](tfg) | Constraint-guided antibody–antigen inference (TFG) | four antibody–antigen complexes with contact and pocket constraints, and a checker script; see [`tfg/README.md`](tfg/README.md) |

Run every command from the repository root; the inputs refer to their MSA and
template files through paths relative to it.
