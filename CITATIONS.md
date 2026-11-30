# Academic Citations and References

If you use **CAD-Peptides** in a scientific publication, thesis, or presentation, please cite this software (via [`CITATION.cff`](CITATION.cff)) **and** the foundational biophysical methods, pretrained models, databases, and optional predictors used in your workflow.

---

## 1. Citing CAD-Peptides

```bibtex
@software{tellez_ramirez_2026_cad_peptides,
  author       = {Téllez Ramirez, Germán Alberto},
  title        = {{CAD-Peptides}: Characterize, Analyze, Design \& Predict Amphipathic Alpha-Helical Antimicrobial and Anticancer Peptides},
  year         = {2026},
  version      = {1.0.0},
  institution  = {Corporación Universitaria Empresarial Alexander Von Humboldt},
  license      = {Apache-2.0}
}
```

---

## 2. Protein Language Models, 3D Folding, and Conformal Prediction

- **ESM-2 & ESMFold v1:** Lin, Z. et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130. DOI: `10.1126/science.ade2574`
- **PEP-FOLD4 (optional external PDB import):** Rey, J., Murail, S., de Vries, S., Derreumaux, P., & Tuffery, P. (2023). PEP-FOLD4: a pH-dependent force field for peptide structure prediction in aqueous solution. *Nucleic Acids Research*, 51(W1), W432–W437. DOI: `10.1093/nar/gkad376`
- **3Dmol.js / py3Dmol:** Rego, N., & Koes, D. (2015). 3Dmol.js: molecular visualization with WebGL. *Bioinformatics*, 31(8), 1322–1324. DOI: `10.1093/bioinformatics/btu829`
- **Conformal Prediction (`MAPIE`):** Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer; Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized Quantile Regression. *NeurIPS*; Taquet, V. et al. (2022). MAPIE: an open-source library for distribution-free uncertainty quantification. *arXiv:2207.12274*.
- **LightGBM:** Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*, 30.
- **Optuna:** Akiba, T. et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD '19*, 2623–2631. DOI: `10.1145/3292500.3330701`

---

## 3. Biophysical Equations, Cheminformatics, and Multi-Objective Optimization

- **Hydrophobic Moment (2D) & Eisenberg Consensus Scale:** Eisenberg, D., Weiss, R. M., & Terwilliger, T. C. (1982). The helical hydrophobic moment: a measure of the amphiphilicity of a helix. *Nature*, 299, 371–374; Eisenberg, D. et al. (1984). Analysis of membrane and surface protein sequences with the hydrophobic moment plot. *J. Mol. Biol.*, 179(1), 125–142.
- **3D Hydrophobic Moment (`3D-HM`):** Reißer, S., Strandberg, E., Steinbrecher, T., & Ulrich, A. S. (2014). 3D Hydrophobic Moment Vectors as a Tool to Characterize the Surface Polarity of Amphiphilic Peptides. *Biophysical Journal*, 106(11), 2385–2394. DOI: `10.1016/j.bpj.2014.04.020`
- **GRAVY Hydropathy Scale:** Kyte, J., & Doolittle, R. F. (1982). A simple method for displaying the hydropathic character of a protein. *J. Mol. Biol.*, 157(1), 105–132.
- **Aliphatic Index:** Ikai, A. (1980). Thermostability and aliphatic index of globular proteins. *J. Biochem.*, 88(6), 1895–1898.
- **Instability Index:** Guruprasad, K., Reddy, B. V. B., & Pandit, M. W. (1990). Correlation between stability of a protein and its dipeptide composition. *Protein Engineering*, 4(2), 155–161.
- **Boman Protein-Binding Index:** Boman, H. G. (2003). Antibacterial peptides: basic facts and emerging concepts. *J. Intern. Med.*, 254(3), 197–215.
- **AGGRESCAN Aggregation Scale:** Conchillo-Solé, O. et al. (2007). AGGRESCAN: a server for the prediction and evaluation of "hot spots" of aggregation in polypeptides. *BMC Bioinformatics*, 8, 65. DOI: `10.1186/1471-2105-8-65`
- **Analytical Serum Half-Life (`t1/2`):** Cavaco, M. et al. (2021). Estimating Peptide Half-Life in Serum from Tunable, Sequence-Related Physicochemical Properties. *ChemMedChem*, 16(18), 2825–2832. DOI: `10.1002/cmdc.202100237`
- **Derringer-Suich Desirability Function:** Derringer, G., & Suich, R. (1980). Simultaneous Optimization of Several Response Variables. *Journal of Quality Technology*, 12(4), 214–219.
- **NSGA-II & `pymoo`:** Deb, K. et al. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Trans. Evol. Comput.*, 6(2), 182–197; Blank, J., & Deb, K. (2020). pymoo: Multi-Objective Optimization in Python. *IEEE Access*, 8, 89497–89509.
- **UMAP:** McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. *arXiv:1802.03426*.
- **RDKit:** Landrum, G. et al. RDKit: Open-source cheminformatics. https://www.rdkit.org
- **Biopython:** Cock, P. J. A. et al. (2009). Biopython: freely available Python tools for computational molecular biology and bioinformatics. *Bioinformatics*, 25(11), 1422–1423.
- **BLOSUM62 Substitution Matrix:** Henikoff, S., & Henikoff, J. G. (1992). Amino acid substitution matrices from protein blocks. *PNAS*, 89(22), 10915–10919.
- **Clustal Omega (Optional Local CLI Backend):** Sievers, F. et al. (2011). Fast, scalable generation of high-quality protein multiple sequence alignments using Clustal Omega. *Molecular Systems Biology*, 7, 539. DOI: `10.1038/msb.2011.75`
- **RasMol Amino Acid Color Scheme:** Sayle, R. A., & Milner-White, E. J. (1995). RASMOL: biomolecular graphics for all. *Trends in Biochemical Sciences*, 20(9), 374–376.

---

## 4. Public Peptide Databases

- **DBAASP v3:** Pirtskhalava, M. et al. (2021). DBAASP v3: database of antimicrobial/cytotoxic activity and structure of peptides as a resource for development of new therapeutics. *Nucleic Acids Research*, 49(D1), D288–D297.
- **DRAMP 3.0:** Shi, G. et al. (2022). DRAMP 3.0: an enhanced comprehensive data repository of antimicrobial peptides. *Nucleic Acids Research*, 50(D1), D488–D496.
- **APD3:** Wang, G., Li, X., & Wang, Z. (2016). APD3: the antimicrobial peptide database as a tool for research and education. *Nucleic Acids Research*, 44(D1), D1087–D1093.
- **CancerPPD:** Tyagi, A. et al. (2015). CancerPPD: a database of anticancer peptides and proteins. *Nucleic Acids Research*, 43(D1), D837–D843.

---

## 5. Optional External CLI Predictors (Cite When Installed & Enabled)

- **AntiCP 2.0:** Agrawal, P. et al. (2021). AntiCP 2.0: an updated model for predicting anticancer peptides. *Briefings in Bioinformatics*, 22(3), bbaa153.
- **ToxinPred 3.0:** Rathore, A. S. et al. (2024). ToxinPred 3.0: An improved method for predicting the toxicity of peptides. *Computers in Biology and Medicine*, 179, 108926.
- **HemoPI 2.0:** Chaudhary, K. et al. (2016) & Raghava Lab HemoPI 2.0 hemolytic peptide prediction framework. *Scientific Reports*, 6, 22843. DOI: `10.1038/srep22843`
- **Macrel:** Santos-Júnior, C. D. et al. (2020). Macrel: antimicrobial peptide screening in genomes and metagenomes. *PeerJ*, 8, e10555.
- **xDeep-AcPEP:** Chen, J. et al. (2021). xDeep-AcPEP: Deep Learning Method to Predict Anticancer Peptide Activity Based on Applicability Domain. *J. Chem. Inf. Model.*, 61(8), 3789–3802.
- **MLACP 2.0:** Shoombuatong, W. et al. (2022). MLACP 2.0: An updated machine learning tool for anticancer peptide prediction. *Computational and Structural Biotechnology Journal*, 20, 4473–4482.
- **PyAMPA:** Ramos-Llorens, M. et al. (2024). PyAMPA: a high-throughput prediction and optimization tool for antimicrobial peptides. *mSystems*, 9(3).
