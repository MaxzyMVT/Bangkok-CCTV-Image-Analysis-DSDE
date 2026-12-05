"""Regression tests for PyDuckLake integration, ML Gold tables, and Streamlit dashboard."""

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


class PyDuckLakeAndApiTests(unittest.TestCase):
    def test_dataset_root_resolves_without_hardcoded_missing_drive(self):
        from DataAnalysis.rain import common

        self.assertTrue((common.DATASET_ROOT / "dataset" / "100_cameras").exists())

    def test_gold_ml_and_correlation_tables_exist_in_ducklake(self):
        from DataEngineering.lakehouse_pipeline import lake_has_table, query_lake

        for tbl in ("ml_metrics", "ml_feature_importance", "ml_predictions", "rain_correlations", "rain_camera_hour"):
            self.assertTrue(lake_has_table("gold", tbl), f"Missing lake.gold.{tbl}")
        self.assertGreater(len(query_lake("SELECT * FROM lake.gold.ml_metrics")), 5)
        self.assertGreater(len(query_lake("SELECT * FROM lake.gold.rain_correlations")), 10)


class DashboardAppTests(unittest.TestCase):
    def test_dashboard_has_no_mermaid_text(self):
        src = (ROOT / "DataAnalysis" / "dashboard.py").read_text(encoding="utf-8").lower()
        self.assertNotIn("mermaid", src)

    def test_streamlit_dashboard_renders_all_tabs_without_errors(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "DataAnalysis" / "dashboard.py"), default_timeout=60)
        at.run()
        self.assertFalse(list(at.exception), msg=f"Unexpected exceptions: {list(at.exception)}")
        self.assertFalse(list(at.error), msg=f"Unexpected errors: {list(at.error)}")
        self.assertEqual(len(at.tabs), 8)
        self.assertEqual(at.tabs[0].label, "Overview & Timing")
        self.assertEqual(at.tabs[3].label, "Network & Traffic Heatmap")
        self.assertEqual(at.tabs[7].label, "City Pulse & Zone Classification")

        at.button(key="lang_toggle_btn").click().run()
        self.assertFalse(list(at.exception), msg=f"Unexpected Thai exceptions: {list(at.exception)}")
        self.assertFalse(list(at.error), msg=f"Unexpected Thai errors: {list(at.error)}")
        self.assertEqual(at.tabs[0].label, "ภาพรวมและช่วงเวลา")
        self.assertEqual(at.tabs[3].label, "เครือข่ายคมนาคมและแผนที่ความร้อนจราจร")
        self.assertEqual(at.tabs[7].label, "จัดกลุ่มโซนเมือง (City Pulse)")
        self.assertIn("ระบบวิเคราะห์สภาพจราจร", at.title[0].value)

        at.button(key="lang_toggle_btn").click().run()
        self.assertFalse(list(at.exception))
        self.assertEqual(at.tabs[0].label, "Overview & Timing")


class NetworkAndPowerBITests(unittest.TestCase):
    def test_sparse_network_graph_has_clean_edges_and_communities(self):
        from DataAnalysis.rain import network_viz
        from DataEngineering.lakehouse_pipeline import query_lake

        cams = query_lake("SELECT * FROM lake.gold.rain_camera").merge(
            query_lake("SELECT camera_id, effect_pct, label FROM lake.gold.rain_camera_effect"),
            on="camera_id",
            how="left",
        )
        rail = query_lake(
            "SELECT name_th AS name, name_en, primary_system AS network, latitude, longitude "
            "FROM lake.silver.transit_stations WHERE latitude IS NOT NULL AND longitude IS NOT NULL"
        )
        rail["station_label"] = rail["name"].fillna(rail["name_en"]).fillna("Rail Station")
        G = network_viz.build_bangkok_network(cams, rail, rail_radius_m=800, cam_radius_m=900, k_rail=1, k_cam=2)
        self.assertGreater(G.number_of_nodes(), 50)
        self.assertGreater(G.number_of_edges(), 50)
        self.assertLess(G.number_of_edges(), 300)

        comms = network_viz.detect_communities(G)
        self.assertGreaterEqual(len(set(comms.values())), 10)
        cam_df, comm_df = network_viz.connection_summary_tables(G, comms)
        self.assertFalse(cam_df.empty)
        self.assertFalse(comm_df.empty)
        self.assertIn("Linked Stations", cam_df.columns)
        self.assertIn("Neighbor Cameras", cam_df.columns)
        self.assertIn("Station Hubs", comm_df.columns)
        self.assertIn("Mean Rain Effect (%)", comm_df.columns)

    def test_powerbi_pbip_project_and_story_files_valid(self):
        pb_dir = ROOT / "DataAnalysis" / "PowerBI"
        pbip = json.loads((pb_dir / "Bangkok_Rain_Traffic_Story.pbip").read_text(encoding="utf-8"))
        self.assertIn("artifacts", pbip)

        sm_def = pb_dir / "Bangkok_Rain_Traffic_Story.SemanticModel" / "definition"
        for req in (
            sm_def / "model.tmdl",
            sm_def / "database.tmdl",
            sm_def / "tables" / "executive_story.tmdl",
            sm_def / "tables" / "ui_lang.tmdl",
            sm_def / "tables" / "camera_summary.tmdl",
            sm_def / "tables" / "city_effect.tmdl",
            sm_def / "tables" / "class_effect.tmdl",
            sm_def / "tables" / "rain_onset.tmdl",
            sm_def / "tables" / "zone_summary.tmdl",
            sm_def / "tables" / "zone_curves.tmdl",
            sm_def / "tables" / "top_cameras.tmdl",
            sm_def / "tables" / "ml_summary.tmdl",
            sm_def / "tables" / "ml_metrics.tmdl",
        ):
            self.assertTrue(req.exists(), f"Missing SemanticModel file: {req}")

        if (sm_def / "relationships.tmdl").exists():
            rel_txt = (sm_def / "relationships.tmdl").read_text(encoding="utf-8")
            self.assertNotIn("fromTable:", rel_txt)
            self.assertNotIn("toTable:", rel_txt)
        model_txt = (sm_def / "model.tmdl").read_text(encoding="utf-8")
        self.assertIn("PBI_QueryOrder", model_txt)
        self.assertIn("fastCombine", model_txt)
        rebound_txt = (sm_def / "tables" / "rebound.tmdl").read_text(encoding="utf-8")
        self.assertIn("partition rebound_src = m", rebound_txt)
        self.assertIn("Compression.GZip", rebound_txt)
        self.assertNotIn("File.Contents(", rebound_txt)

        rep_def = pb_dir / "Bangkok_Rain_Traffic_Story.Report" / "definition"
        pages = json.loads((rep_def / "pages" / "pages.json").read_text(encoding="utf-8"))
        self.assertEqual(len(pages["pageOrder"]), 6)
        for pid in pages["pageOrder"]:
            page_json = json.loads((rep_def / "pages" / pid / "page.json").read_text(encoding="utf-8"))
            self.assertEqual(page_json["name"], pid)
            slicer_vis = list((rep_def / "pages" / pid / "visuals").glob("*_lang/visual.json"))
            self.assertEqual(len(slicer_vis), 0, f"Unexpected language slicer on {pid}")

        visual_files = list((rep_def / "pages").rglob("visual.json"))
        self.assertGreaterEqual(len(visual_files), 35)
        for vf in visual_files:
            self.assertLess(len(str(vf)), 255, f"Windows MAX_PATH risk: {vf}")
            vjson = json.loads(vf.read_text(encoding="utf-8"))
            self.assertIn("visual", vjson)
            self.assertNotEqual(vjson["visual"].get("visualType"), "slicer")

        story_csv = (ROOT / "DataAnalysis" / "output" / "executive_story.csv").read_text(encoding="utf-8")
        self.assertIn("Localized Modal Shift", story_csv)
        self.assertIn("City Pulse Urban Zones", story_csv)
        for forbidden in ("hackathon", "storytelling", "story arc"):
            self.assertNotIn(forbidden, story_csv.lower())


if __name__ == "__main__":
    unittest.main()
