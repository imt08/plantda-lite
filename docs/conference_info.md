# ICETCI 2026 Paper Project

## Conference Details

| Field | Details |
|-------|---------|
| **Conference** | ICETCI 2026 - 6th International Conference on Emerging Techniques in Computational Intelligence |
| **Location** | Mahindra University, Hyderabad, India |
| **Dates** | August 19-22, 2026 |
| **Website** | https://ietcint.com/ |
| **Submission Portal** | EDAS (edas.info/N34670) |

## Important Dates

| Milestone | Date |
|-----------|------|
| Paper Submission Deadline | **March 20, 2026** |
| Notification of Acceptance | June 15, 2026 |
| Camera Ready Deadline | June 30, 2026 |
| Early Registration | June 30, 2026 |
| Conference | August 19-22, 2026 |

## Paper Requirements

- **Page limit:** Up to 8 pages (IEEE format)
- **Template:** IEEE Conference Proceedings
- **Indexing:** IEEE Xplore (confirmed)

## Relevant Tracks

### Models Track
- Neural Networks
- Deep Learning
- Large Language Models
- Transformers (under Sequence Modelling)
- Explainable AI
- Physics Informed Neural Networks

### Applications Track
- Remote Sensing
- Autonomous Systems
- Intelligent Transportation Systems
- Climate Science
- Computer Vision

---

## Our Constraints

| Constraint | Details |
|------------|---------|
| **Timeline** | 8 days (March 12-20, 2026) |
| **Team** | Solo researcher |
| **Compute budget** | ~$50 USD for cloud GPU |
| **Hardware** | None (no drones, robots, etc.) |
| **Data collection** | Not possible - must use public datasets |

## Goals

1. **Primary:** Get paper accepted and published in IEEE Xplore
2. **Secondary:** Learn transformer/neural network architecture deeply
3. **Interest areas:** Aerospace (flights, rockets, space), but open to other domains

---

## Topic Selection

### Status: IN PROGRESS

### Requirements for topic:
- [ ] Feasible in 8 days solo
- [ ] Uses publicly available datasets
- [ ] Fits within $50 compute budget
- [ ] Matches ICETCI tracks
- [ ] Has clear novelty angle
- [ ] Good acceptance probability

### Available Public Datasets (Researched)

#### 🚀 Spacecraft Telemetry (BEST OPTION)
| Dataset | Description | Source |
|---------|-------------|--------|
| **NASA SMAP/MSL** | 81 channels of telemetry from Mars rover Curiosity + SMAP satellite. Labeled anomalies. | [Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) |
| **ESA OPS-SAT** | 2-night telemetry from ESA CubeSat mission (May 2024) | ESA |
| **Telemanom** | Framework + data for LSTM anomaly detection on spacecraft | [GitHub](https://github.com/khundman/telemanom) |

#### ✈️ Aviation/Flights
| Dataset | Description | Source |
|---------|-------------|--------|
| **NASA Sherlock** | Historical flight trajectories + weather data (2019+) | NASA (may need access request) |
| **OpenSky Network** | ADS-B flight tracking data | opensky-network.org |

#### 🛰️ Rockets
| Dataset | Description | Source |
|---------|-------------|--------|
| **SpaceX Telemetry** | Extracted from YouTube webcasts (velocity, altitude) | [GitHub](https://github.com/shahar603/Telemetry-Data) |
| **SpaceX Launch Data** | Launch metadata | [Kaggle](https://www.kaggle.com/scoleman/spacex-launch-data) |

---

### Candidate Topics (Ranked by Feasibility)

#### 🥇 Topic 1: Transformer-based Spacecraft Anomaly Detection (RECOMMENDED)
- **Dataset:** NASA SMAP/MSL (ready to use on Kaggle)
- **Task:** Anomaly detection in multivariate time-series telemetry
- **Why good:**
  - Dataset is clean, labeled, and well-documented
  - Active research area with clear baselines to compare
  - Recent 2024 paper used Transformers (92.9% precision) - room for improvements
  - Directly teaches you Transformer architecture
  - Fits compute budget (small dataset)
- **Novelty angle options:**
  - Compare multiple Transformer variants (vanilla, Informer, Autoformer, PatchTST)
  - Add explainability component (attention visualization)
  - Lightweight/efficient Transformer for edge deployment

#### 🥈 Topic 2: Flight Trajectory Prediction with Transformers
- **Dataset:** OpenSky Network or NASA Sherlock
- **Task:** Predict aircraft trajectory given initial conditions
- **Why good:**
  - Your interest in flights
  - Sequence modeling fits Transformers well
- **Concerns:**
  - Data access may be harder (NASA Sherlock needs request)
  - More preprocessing required
  - Less clear baselines

#### 🥉 Topic 3: SpaceX Rocket Telemetry Analysis
- **Dataset:** SpaceX extracted telemetry from GitHub
- **Task:** Trajectory prediction or anomaly detection
- **Why good:**
  - Cool factor (rockets!)
  - Unique dataset
- **Concerns:**
  - Small dataset (extracted from videos)
  - Data quality uncertain
  - Fewer papers to compare against

---

## Literature Review

*(To be filled)*

### Key Papers:
1.
2.
3.

### Gaps Identified:
1.
2.
3.

---

## Methodology

*(To be filled after topic selection)*

### Dataset:
- Name:
- Source:
- Size:
- Description:

### Approach:
-

### Baselines:
-

### Evaluation Metrics:
-

---

## Timeline

| Day | Date | Tasks |
|-----|------|-------|
| 1 | March 12 | Finalize topic, start literature review |
| 2 | March 13 | Complete literature review, finalize methodology |
| 3 | March 14 | Dataset preparation, initial experiments |
| 4 | March 15 | Main experiments |
| 5 | March 16 | Complete experiments, analyze results |
| 6 | March 17 | Start writing paper |
| 7 | March 18 | Complete draft |
| 8 | March 19 | Revisions, formatting |
| 9 | March 20 | Final review, submit |

---

## Notes

- Focus on aerospace/aviation/space domain if feasible datasets exist
- Prioritize acceptance probability over groundbreaking novelty
- Paper type TBD based on topic (benchmarking vs. novel application vs. small architectural modification)
