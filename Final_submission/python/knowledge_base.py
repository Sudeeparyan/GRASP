"""
GRASP Demo — RAG Knowledge Base
Simulated retrieval of traffic regulations, historical scenarios, and HD map data.
"""

import time
import random


class KnowledgeBase:
    """Simulated RAG knowledge base containing traffic regulations."""

    def __init__(self):
        self.regulations = [
            {
                "id": "REG-001", "type": "regulation",
                "title": "Right-of-Way at Intersections",
                "content": ("Vehicles arriving simultaneously at an uncontrolled intersection "
                            "must yield to the vehicle on the right. First-arriving vehicle has priority."),
                "keywords": ["intersection", "right-of-way", "yield", "priority", "crossing"],
                "source": "Road Traffic Act 1961, Section 45",
            },
            {
                "id": "REG-002", "type": "regulation",
                "title": "Pedestrian Crossing Priority",
                "content": ("Vehicles must yield to pedestrians at marked and unmarked crosswalks. "
                            "Full stop required when pedestrian is within the crossing zone."),
                "keywords": ["pedestrian", "crosswalk", "crossing", "stop", "yield"],
                "source": "Road Safety Authority Guidelines, Chapter 7",
            },
            {
                "id": "REG-003", "type": "regulation",
                "title": "Emergency Vehicle Protocol",
                "content": ("All vehicles must yield right-of-way to emergency vehicles with active sirens. "
                            "Pull to the left side and stop until the emergency vehicle passes."),
                "keywords": ["emergency", "siren", "ambulance", "fire", "police", "yield"],
                "source": "Road Traffic Act 1961, Section 23",
            },
            {
                "id": "REG-004", "type": "regulation",
                "title": "Highway Merge Rules",
                "content": ("Merging vehicles must yield to traffic already on the highway. "
                            "Use acceleration lane to match highway speed before merging."),
                "keywords": ["merge", "highway", "acceleration", "lane", "yield"],
                "source": "Rules of the Road, Section 12.3",
            },
            {
                "id": "REG-005", "type": "regulation",
                "title": "Speed Limit Compliance",
                "content": ("Maximum speed in urban areas is 50 km/h. "
                            "School zones have a reduced limit of 30 km/h during school hours."),
                "keywords": ["speed", "limit", "urban", "school", "zone"],
                "source": "Speed Limits Regulations 2004",
            },
            {
                "id": "REG-006", "type": "regulation",
                "title": "Lane Change Protocol",
                "content": ("Signal intent at least 3 seconds before lane change. "
                            "Check mirrors and blind spots. Maintain safe following distance."),
                "keywords": ["lane", "change", "signal", "mirror", "blind"],
                "source": "Rules of the Road, Section 8.2",
            },
            {
                "id": "REG-007", "type": "regulation",
                "title": "Safe Following Distance",
                "content": ("Maintain a minimum 2-second gap to the vehicle ahead. "
                            "Increase to 4 seconds in wet conditions."),
                "keywords": ["following", "distance", "gap", "spacing", "tailgating"],
                "source": "RSA Safe Driving Guidelines",
            },
            {
                "id": "REG-008", "type": "historical",
                "title": "Intersection Near-Miss Pattern",
                "content": ("Historical data shows 34% of intersection collisions due to simultaneous "
                            "arrival with unclear priority. Intention sharing reduces this by 89%."),
                "keywords": ["intersection", "collision", "near-miss", "simultaneous", "historical"],
                "source": "GRASP Historical DB",
            },
            {
                "id": "REG-009", "type": "map",
                "title": "HD Map — Intersection Layout",
                "content": ("4-way intersection at coordinates (245, 312). Lane width: 3.5m. "
                            "Speed limit: 50 km/h. No traffic signals. Yield signs on minor road."),
                "keywords": ["map", "intersection", "layout", "lane", "geometry"],
                "source": "HD Map Database v3.2",
            },
            {
                "id": "REG-010", "type": "historical",
                "title": "Aggressive Driver Behavior Pattern",
                "content": ("Aggressive vehicles exhibit sudden lane changes, tailgating (<1s gap), "
                            "and speed >20% above limit. Recommended: increase safety margin by 50%."),
                "keywords": ["aggressive", "lane", "tailgating", "speed", "dangerous"],
                "source": "GRASP Historical DB",
            },
        ]

        # Scenario-to-regulation relevance mapping
        self._scenario_map = {
            1: ["REG-001", "REG-008", "REG-009"],  # 2-Car Intersection
            2: ["REG-001", "REG-008", "REG-009"],  # 3-Car Intersection
            3: ["REG-001", "REG-008", "REG-009"],  # 4-Car Coordinated
            4: ["REG-004", "REG-006", "REG-007"],  # Highway Merge
            5: ["REG-001", "REG-004", "REG-009"],  # T-Junction
            6: ["REG-002", "REG-005", "REG-007"],  # Pedestrian Crossing
            7: ["REG-010", "REG-006", "REG-007"],  # Aggressive Driver
            8: ["REG-003", "REG-006", "REG-007"],  # Emergency Response
        }

    def retrieve(self, scenario_id, top_k=3):
        """
        Simulate RAG retrieval for a given scenario.
        Returns relevant regulations with simulated similarity scores and timing.
        """
        start = time.perf_counter()

        relevant_ids = self._scenario_map.get(scenario_id, ["REG-001", "REG-005", "REG-007"])
        results = []

        for reg in self.regulations:
            if reg["id"] in relevant_ids:
                similarity = round(random.uniform(0.85, 0.96), 2)
                results.append({**reg, "similarity": similarity})

        # Sort by similarity descending
        results.sort(key=lambda r: r["similarity"], reverse=True)
        results = results[:top_k]

        elapsed_ms = (time.perf_counter() - start) * 1000
        # Simulate realistic RAG latency (paper: ~45ms)
        simulated_latency = 45.0

        return {
            "results": results,
            "actual_latency_ms": round(elapsed_ms, 2),
            "simulated_latency_ms": simulated_latency,
            "pipeline": [
                "Query constructed from scenario context",
                f"Hybrid search: {len(results)} candidates found",
                "Cross-encoder re-ranking applied (precision: 0.72 → 0.89)",
                "Semantic chunking + citation injection complete",
            ],
        }

    def get_regulation(self, reg_id):
        """Get a specific regulation by ID."""
        for reg in self.regulations:
            if reg["id"] == reg_id:
                return reg
        return None

    def get_action_recommendation(self, scenario_id):
        """Get recommended action based on retrieved knowledge."""
        recommendations = {
            1: {"action": "YIELD", "reason": "Right-of-way rule applies (REG-001)"},
            2: {"action": "YIELD", "reason": "Multi-vehicle intersection — coordinate via A2A (REG-001)"},
            3: {"action": "YIELD", "reason": "4-way coordinated — sequential passage required (REG-001)"},
            4: {"action": "MERGE_CAUTIOUS", "reason": "Yield to highway traffic (REG-004)"},
            5: {"action": "YIELD", "reason": "T-junction yield to main road (REG-001, REG-004)"},
            6: {"action": "STOP", "reason": "Pedestrian in crossing zone — full stop required (REG-002)"},
            7: {"action": "DEFENSIVE", "reason": "Aggressive driver detected — increase safety margin (REG-010)"},
            8: {"action": "PULL_OVER", "reason": "Emergency vehicle approaching — yield right-of-way (REG-003)"},
        }
        return recommendations.get(scenario_id, {"action": "PROCEED", "reason": "Default safe action"})
