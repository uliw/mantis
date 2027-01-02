import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from mantis.plot_data_new import load_layout_from_file, plot


@pytest.fixture
def sample_df():
    z = np.linspace(0, 1, 50)
    phi = 0.8 * np.ones_like(z)
    return pd.DataFrame({
        "z": z,
        "phi": phi,
        "c_SO4": np.linspace(28.0, 1.0, 50),
        "c_HS": np.linspace(0.01, 5.0, 50),
        "c_O2": np.linspace(0.2, 0.0, 50),
        "c_Fe3": np.linspace(10.0, 1.0, 50),
        "c_FeS": np.linspace(0.1, 8.0, 50),
        "c_S0": np.linspace(0.05, 0.5, 50),
        "f_SO4": -np.linspace(1e-6, 1e-8, 50),
        "f_FeS": np.linspace(1e-7, 1e-9, 50),
        "f_POC_slow": -np.linspace(1e-8, 1e-10, 50),
        "f_POC_fast": -np.linspace(1e-7, 1e-9, 50),
        "D_bio": 1e-9 * np.ones_like(z),
        "d34S_SO4": np.linspace(21.0, 45.0, 50),
        "d34S_FeS": np.linspace(-15.0, -10.0, 50),
        "d18O_SO4": np.linspace(10.0, 14.0, 50),
    })


def test_declarative_layout_basic_liquid_and_solid(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
liquid_species = {
    "scale": "log",
    "species": ["SO4", "HS"],
    "lim": (1e-4, 50),
    "units": "mmol/l",
}

solid_species = [
    {
        "scale": "lin",
        "units": ["wt"],
        "relative_to": "Fe",
        "species": ["Fe3", "FeS"],
        "lim": (0, 2),
    }
]
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        assert "first_subplot" in plt_desc
        subplot = plt_desc["first_subplot"]
        assert len(subplot["left"]) == 2
        assert len(subplot["right1"]) == 2
        assert subplot["left_ylabel"] == "Concentration [mmol/l]"
        assert subplot["right1_ylabel"] == "[wt Fe]"
        assert subplot["yscale"] == "log"
        assert subplot["ylim"] == (1e-4, 50)
        assert subplot["right1_ylim"] == (0, 2)


def test_declarative_layout_multiple_solid_axes(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
liquid_species = {
    "species": ["SO4"],
}

solid_species = [
    {
        "units": "wt%",
        "relative_to": "Fe",
        "species": ["FeS"],
    },
    {
        "units": "wt%",
        "relative_to": "S",
        "species": ["S0"],
    },
]
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        subplot = plt_desc["first_subplot"]
        assert "right1" in subplot
        assert "right2" in subplot
        assert subplot["right1_ylabel"] == "[wt% Fe]"
        assert subplot["right2_ylabel"] == "[wt% S]"


def test_declarative_layout_reaction_rates_and_poc(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
reaction_rates = {
    "species": ["SO4", "FeS", "POC", "D_bio"],
}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        assert "second_subplot" in plt_desc
        subplot = plt_desc["second_subplot"]
        assert len(subplot["left"]) == 4
        assert "symlog" in subplot.get("options-left", "")


def test_declarative_layout_isotopes_dual_axes_and_broken_axis(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
isotopes = {
    "species": ["d34S_SO4", "d34S_FeS", "d18O_SO4"],
    "lim": (-45, -37, 20, 30),
}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        assert "third_subplot" in plt_desc
        subplot = plt_desc["third_subplot"]
        # Left has d34S (2 curves), Right1 has d18O (1 curve)
        assert len(subplot["left"]) == 2
        assert "right1" in subplot
        assert len(subplot["right1"]) == 1
        assert r"\delta^{34}" in subplot["left_ylabel"]
        assert r"\delta^{18}" in subplot["right1_ylabel"]
        assert "broken_axis(-45, -37, 20, 30)" in str(subplot.get("options-left"))


def test_declarative_layout_comparison_data_mapping(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        comp_df = pd.DataFrame({
            "depth_cm": np.linspace(0, 100, 20),
            "C_SO4": np.linspace(28.0, 2.0, 20),
            "C_FeS": np.linspace(0.01, 0.5, 20),
        })
        comp_file = os.path.join(tmpdir, "external_data.csv")
        comp_df.to_csv(comp_file, index=False)

        layout_content = f"""
comparison_data = "{comp_file}"

species_mapping = {{
    "z": ["depth_cm", 1 / 100],
    "SO4": ["C_SO4", 1.0],
    "FeS": ["C_FeS", "wt"],
}}

liquid_species = {{
    "species": ["SO4"],
}}

solid_species = [
    {{
        "species": ["FeS"],
        "relative_to": "Fe",
    }}
]
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        subplot = plt_desc["first_subplot"]
        # In left axis: SO4 (mantis) + SO4 (data) -> 2 items
        assert len(subplot["left"]) == 2
        # Comparison series with custom x has format: [ext_z, ext_y, label, style]
        assert subplot["left"][1][3]["linestyle"] == ":"
        # In right1 axis: FeS (mantis) + FeS (data) -> 2 items
        assert len(subplot["right1"]) == 2
        assert subplot["right1"][1][3]["linestyle"] == ":"


def test_declarative_layout_missing_mapped_key_raises(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        comp_df = pd.DataFrame({
            "depth_cm": [0, 10],
            "C_NONEXISTENT": [1, 2],
        })
        comp_file = os.path.join(tmpdir, "external_data.csv")
        comp_df.to_csv(comp_file, index=False)

        # Mapped external column doesn't exist
        layout_content = f"""
comparison_data = "{comp_file}"
species_mapping = {{
    "z": ["depth_cm", 0.01],
    "SO4": ["UNKNOWN_COL", 1.0],
}}
liquid_species = {{"species": ["SO4"]}}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        with pytest.raises(KeyError, match="Mapped external column 'UNKNOWN_COL' does not exist"):
            load_layout_from_file(sample_df, layout_path)


def test_declarative_layout_missing_mantis_species_raises(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        comp_df = pd.DataFrame({"depth_cm": [0, 10], "C_FOO": [1, 2]})
        comp_file = os.path.join(tmpdir, "external_data.csv")
        comp_df.to_csv(comp_file, index=False)

        # Mapped mantis species doesn't exist in simulation dataframe
        layout_content = f"""
comparison_data = "{comp_file}"
species_mapping = {{
    "z": ["depth_cm", 0.01],
    "NONEXISTENT_SPECIES": ["C_FOO", 1.0],
}}
liquid_species = {{"species": ["SO4"]}}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        with pytest.raises(KeyError, match="Species mapping key 'NONEXISTENT_SPECIES' does not exist"):
            load_layout_from_file(sample_df, layout_path)


def test_declarative_layout_colormap_override(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
colormap_override = {
    "SO4": {"color": "magenta", "lw": 4, "fill_only": True},
}

liquid_species = {
    "species": ["SO4"],
}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        style = plt_desc["first_subplot"]["left"][0][2]
        assert style["color"] == "magenta"
        assert style["lw"] == 4
        assert style["fill_only"] is True


def test_empty_declarative_layout_raises(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_path = os.path.join(tmpdir, "empty_layout.py")
        with open(layout_path, "w") as f:
            f.write("# empty layout\n")

        with pytest.raises(ValueError, match="must define at least one of"):
            load_layout_from_file(sample_df, layout_path)


def test_reaction_rates_fill_only_preserved(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
colormap_override = {
    "D_bio": {"color": "#bbbbbb", "lw": 2, "fill_only": True, "zorder": -10},
    "SO4": {"color": "cornflowerblue", "fillonly": True},
}
reaction_rates = {
    "species": ["SO4", "D_bio", ("FeS", {"fill_only": True, "color": "orange"})],
}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        subplot = plt_desc["second_subplot"]
        # SO4:
        so4_style = subplot["left"][0][2]
        assert so4_style["fill_only"] is True
        assert so4_style["color"] == "cornflowerblue"
        # D_bio:
        dbio_style = subplot["left"][1][2]
        assert dbio_style["fill_only"] is True
        assert dbio_style["color"] == "#bbbbbb"
        assert dbio_style["zorder"] == -10
        # FeS inline:
        fes_style = subplot["left"][2][2]
        assert fes_style["fill_only"] is True
        assert fes_style["color"] == "orange"


def test_isotope_resolution_flexible_naming(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        # Layout uses d34S_SO4, dataframe only has d_SO4
        df_d = sample_df.copy()
        df_d["d_SO4"] = df_d["d34S_SO4"]
        df_d = df_d.drop(columns=["d34S_SO4"])

        layout_content = """
isotopes = {
    "species": ["d34S_SO4"],
}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(df_d, layout_path)
        assert len(plt_desc["third_subplot"]["left"]) == 1
        # Check that it resolved to df_d["d_SO4"] data
        np.testing.assert_allclose(plt_desc["third_subplot"]["left"][0][0], df_d["d_SO4"])


def test_plot_execution_with_fill_only(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
colormap_override = {
    "D_bio": {"color": "#bbbbbb", "lw": 2, "fill_only": True, "zorder": -10},
}
liquid_species = {
    "scale": "log",
    "species": ["SO4"],
}
reaction_rates = {
    "scale": "symlog",
    "species": ["SO4", "D_bio"],
}
isotopes = {
    "species": ["d34S_SO4"],
}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        pdf_path = os.path.join(tmpdir, "test_output.pdf")
        plt_desc = load_layout_from_file(sample_df, layout_path)
        plot(sample_df, display_length=1.0, outfile=pdf_path, show=False, plot_description=plt_desc)
        assert os.path.exists(pdf_path)
        assert os.path.getsize(pdf_path) > 0


def test_shared_color_for_related_species_across_panels(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
liquid_species = {
    "species": ["SO4"],
}
solid_species = [
    {
        "species": ["FeS"],
        "relative_to": "Fe",
    }
]
reaction_rates = {
    "species": ["FeS", "SO4"],
}
isotopes = {
    "species": ["d34S_SO4", "d34S_FeS"],
}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        
        # Panel 1: SO4 (left) and FeS (right1)
        so4_p1_color = plt_desc["first_subplot"]["left"][0][2]["color"]
        fes_p1_color = plt_desc["first_subplot"]["right1"][0][2]["color"]

        # Panel 2: FeS (index 0) and SO4 (index 1)
        fes_p2_color = plt_desc["second_subplot"]["left"][0][2]["color"]
        so4_p2_color = plt_desc["second_subplot"]["left"][1][2]["color"]

        # Panel 3: d34S_SO4 (index 0) and d34S_FeS (index 1)
        d_so4_p3_color = plt_desc["third_subplot"]["left"][0][2]["color"]
        d_fes_p3_color = plt_desc["third_subplot"]["left"][1][2]["color"]

        # Assert shared color across all panels
        assert so4_p1_color == so4_p2_color == d_so4_p3_color, (
            f"SO4 colors mismatch: P1={so4_p1_color}, P2={so4_p2_color}, P3={d_so4_p3_color}"
        )
        assert fes_p1_color == fes_p2_color == d_fes_p3_color, (
            f"FeS colors mismatch: P1={fes_p1_color}, P2={fes_p2_color}, P3={d_fes_p3_color}"
        )


def test_shared_color_with_custom_colormap_cycling(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a dataframe with novel species names not in geochem defaults
        df_custom = sample_df.copy()
        df_custom["c_NovelA"] = df_custom["c_SO4"]
        df_custom["c_NovelB"] = df_custom["c_HS"]
        df_custom["f_NovelA"] = df_custom["f_SO4"]
        df_custom["f_NovelB"] = df_custom["f_FeS"]
        df_custom["d34S_NovelA"] = df_custom["d34S_SO4"]

        layout_content = """
colormap = "Set1"
liquid_species = {
    "species": ["NovelA", "NovelB"],
}
reaction_rates = {
    "species": ["NovelB", "NovelA"],
}
isotopes = {
    "species": ["d34S_NovelA"],
}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(df_custom, layout_path)

        a_p1_color = plt_desc["first_subplot"]["left"][0][2]["color"]
        b_p1_color = plt_desc["first_subplot"]["left"][1][2]["color"]

        b_p2_color = plt_desc["second_subplot"]["left"][0][2]["color"]
        a_p2_color = plt_desc["second_subplot"]["left"][1][2]["color"]

        d_a_p3_color = plt_desc["third_subplot"]["left"][0][2]["color"]

        assert a_p1_color == a_p2_color == d_a_p3_color
        assert b_p1_color == b_p2_color
        assert a_p1_color != b_p1_color


def test_solid_species_relative_to_none_or_missing(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        sample_df_with_ph = sample_df.copy()
        sample_df_with_ph["pH"] = 7.5

        layout_content = """
solid_species = [
    {
        "scale": "lin",
        "units": "wt",
        "relative_to": "Fe",
        "species": ["FeS"],
    },
    {
        "scale": "lin",
        "units": "pH",
        "relative_to": None,
        "species": ["pH"],
    },
    {
        "scale": "lin",
        "units": "dimensionless",
        "species": ["phi"],
    },
]
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df_with_ph, layout_path)
        first_sp = plt_desc["first_subplot"]

        # right1 has relative_to="Fe"
        assert first_sp["right1_ylabel"] == "[wt Fe]"
        assert first_sp["right1"][0][1] == "FeS [wt% Fe]"

        # right2 has relative_to=None
        assert first_sp["right2_ylabel"] == "[pH]"
        assert first_sp["right2"][0][1] == "pH"

        # right3 has missing relative_to
        assert first_sp["right3_ylabel"] == "[dimensionless]"
        assert first_sp["right3"][0][1] == "phi"


def test_custom_plot_panels_arbitrary_ordering_and_assignment(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
liquid_species_1 = liquid_species({
    "scale": "log",
    "species": ["SO4", "HS"],
    "lim": (1e-4, 30),
    "units": "mmol/l",
    "position": "left",
})

solid_species_1 = solid_species({
    "scale": "lin",
    "units": "wt%",
    "relative_to": "Fe",
    "species": ["FeS"],
    "lim": (0, 2),
    "position": "right",
})

reaction_rates_1 = reaction_rates({
    "species": ["SO4", "FeS"],
    "position": "left",
})

isotopes_1 = isotopes({
    "species": ["d34S_SO4", "d34S_FeS"],
    "lim": (-45, -37, 20, 30),
    "position": "left",
})

liquid_species_2 = liquid_species({
    "scale": "lin",
    "species": ["O2"],
    "units": "mmol/l",
})

# Flexible panel composition:
# Panel 1: Isotopes on top
# Panel 2: Liquids (left) + Solids (right)
# Panel 3: Reaction rates
# Panel 4: Another liquid panel (e.g. O2)
plot_panels = [
    [isotopes_1],
    [liquid_species_1, solid_species_1],
    [reaction_rates_1],
    [liquid_species_2],
]
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)

        assert "first_subplot" in plt_desc
        assert "second_subplot" in plt_desc
        assert "third_subplot" in plt_desc
        assert "fourth_subplot" in plt_desc

        # Panel 1 is isotopes
        p1 = plt_desc["first_subplot"]
        assert len(p1["left"]) == 2
        assert r"\delta^{34}" in p1["left_ylabel"]
        assert "broken_axis(-45, -37, 20, 30)" in str(p1.get("options-left"))

        # Panel 2 is liquid + solid
        p2 = plt_desc["second_subplot"]
        assert len(p2["left"]) == 2
        assert p2["left_ylabel"] == "Concentration [mmol/l]"
        assert "right1" in p2
        assert len(p2["right1"]) == 1
        assert p2["right1_ylabel"] == "[wt% Fe]"

        # Panel 3 is reaction rates
        p3 = plt_desc["third_subplot"]
        assert len(p3["left"]) == 2
        assert "reaction rate" in p3["left_ylabel"]

        # Panel 4 is liquid_species_2 (O2)
        p4 = plt_desc["fourth_subplot"]
        assert len(p4["left"]) == 1
        assert p4["left"][0][1] == r"O$_{2}$"
        assert p4["yscale"] == "linear"

        # Verify unified entity color sharing across the panels:
        # SO4 in p1 (isotopes), p2 (liquid), p3 (rates) must share the same color
        so4_iso_color = p1["left"][0][2]["color"]
        so4_liq_color = p2["left"][0][2]["color"]
        so4_rr_color = p3["left"][0][2]["color"]
        assert so4_iso_color == so4_liq_color == so4_rr_color

        # FeS in p1 (isotopes), p2 (solids), p3 (rates) must share the same color
        fes_iso_color = p1["left"][1][2]["color"]
        fes_sol_color = p2["right1"][0][2]["color"]
        fes_rr_color = p3["left"][1][2]["color"]
        assert fes_iso_color == fes_sol_color == fes_rr_color

        # Render PDF to confirm end-to-end plotting works without errors
        pdf_path = os.path.join(tmpdir, "panels_test.pdf")
        plot(sample_df, display_length=1.0, outfile=pdf_path, show=False, plot_description=plt_desc)
        assert os.path.exists(pdf_path)
        assert os.path.getsize(pdf_path) > 0


def test_z_scale_and_z_lim_options(sample_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
z_scale = "linear"
z_lim = (0.05, 0.8)

liquid_species = {
    "species": ["SO4"],
}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        first_sp = plt_desc["first_subplot"]
        assert first_sp["xscale"] == "linear"
        assert first_sp["xlim"] == (0.05, 0.8)

        # Verify plot application sets axes limits
        fig, axes = plot(sample_df, display_length=1.0, outfile=None, show=False, plot_description=plt_desc)
        ax = axes[0]
        assert ax.get_xscale() == "linear"
        xlim = ax.get_xlim()
        assert pytest.approx(xlim[0], rel=1e-3) == 0.05
        assert pytest.approx(xlim[1], rel=1e-3) == 0.8


def test_units_scaling_liquid_solid_and_rates(sample_df):
    """Test that specifying units actively scales values from model base units."""
    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = """
liquid_species_1 = liquid_species({
    "species": ["SO4"],
    "units": "uM",
})

solid_species_1 = solid_species({
    "species": ["FeS"],
    "units": "umol/g",
})

reaction_rates_1 = reaction_rates({
    "species": ["SO4"],
    "units": "nmol/(cm^3*d)",
})

plot_panels = [
    [liquid_species_1],
    [solid_species_1],
    [reaction_rates_1],
]
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)

        # 1. Liquid species scaled from mmol/L to uM (factor 1000)
        p1 = plt_desc["first_subplot"]
        y_scaled_liq = p1["left"][0][0]
        np.testing.assert_allclose(y_scaled_liq, sample_df["c_SO4"] * 1000.0)
        assert "[uM]" in p1["left_ylabel"]

        # 2. Solid species scaled to umol/g dry sediment (divided by rho_solid = 2.6)
        # In panel 2, solid_species_1 is the first plot object so it defaults to left
        p2 = plt_desc["second_subplot"]
        y_scaled_solid = p2["left"][0][0]
        np.testing.assert_allclose(y_scaled_solid, sample_df["c_FeS"] / 2.6)
        assert "[umol/g]" in p2["left_ylabel"]

        # 3. Reaction rate scaled from mol/(m^3*s) to nmol/(cm^3*d)
        # 1 mol/(m^3*s) = 1e9 nmol / (1e6 cm^3 * (1/86400 d)) = 86400 * 1000 = 8.64e7 nmol/(cm^3*d)
        p3 = plt_desc["third_subplot"]
        y_scaled_rate = p3["left"][0][0]
        np.testing.assert_allclose(y_scaled_rate, sample_df["f_SO4"] * 8.64e7)
        assert "[nmol/(cm^3*d)]" in p3["left_ylabel"]


def test_species_mapping_unit_conversion(sample_df):
    """Test species_mapping syntax with [col, from_unit, to_unit]."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create external comparison CSV
        ext_csv = os.path.join(tmpdir, "comp_data.csv")
        ext_df = pd.DataFrame({
            "depth_cm": [0.0, 10.0, 50.0],
            "so4_pw": [0.028, 0.020, 0.005],  # mmol/cm^3_pw
            "fe_pw": [1.5e-7, 2.5e-7, 1.0e-7],  # mmol/cm^3_pw
            "fes_solid": [0.03, 0.04, 0.05],   # mmol/cm^3_solid
        })
        ext_df.to_csv(ext_csv, index=False)

        layout_content = f"""
comparison_data = "{os.path.basename(ext_csv)}"

species_mapping = {{
    "z": ["depth_cm", "cm", "m"],
    "SO4": ["so4_pw", "mmol/cm^3_pw", "mmol/L"],
    "Fe2_liq": ["fe_pw", "mmol/cm^3_pw", "nmol/L"],
    "FeS": ["fes_solid", "mmol/cm^3_solid", "wt%"],
}}

liquid_species_1 = liquid_species({{
    "species": ["SO4"],
    "units": "mmol/L",
}})

liquid_species_2 = liquid_species({{
    "species": ["Fe2_liq"],
    "units": "nmol/L",
    "position": "right",
}})

solid_species_1 = solid_species({{
    "species": ["FeS"],
    "units": "wt%",
    "relative_to": "Fe",
}})

plot_panels = [
    [liquid_species_1, liquid_species_2],
    [solid_species_1],
]
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        # Make sure sample_df has Fe2_liq
        df_sim = sample_df.copy()
        df_sim["c_Fe2_liq"] = 1e-4

        plt_desc = load_layout_from_file(df_sim, layout_path)
        p1 = plt_desc["first_subplot"]

        # SO4: external series is at index 1 of left [ez, ey, label, kwargs]
        # raw so4_pw is 0.028 mmol/cm^3 = 28.0 mmol/L
        ext_so4 = p1["left"][1]
        assert ext_so4[3]["linestyle"] == ":"
        np.testing.assert_allclose(ext_so4[1], [28.0, 20.0, 5.0])
        np.testing.assert_allclose(ext_so4[0], [0.0, 0.1, 0.5])  # z in meters

        # Fe2_liq: external series is at index 1 of right1
        # raw fe_pw is 1.5e-7 mmol/cm^3 = 1.5e-7 * 1e9 = 150 nmol/L
        ext_fe = p1["right1"][1]
        assert ext_fe[3]["linestyle"] == ":"
        np.testing.assert_allclose(ext_fe[1], [150.0, 250.0, 100.0])

        # FeS: external series in second_subplot (first object in panel 2 defaults to left)
        # wt% Fe = 0.03 * 55.845 / 26.0 ≈ 0.064436
        p2 = plt_desc["second_subplot"]
        ext_fes = p2["left"][1]
        expected_wt = ext_df["fes_solid"] * 1000.0 * 55.845 / (10000.0 * 2.6)
        np.testing.assert_allclose(ext_fes[1], expected_wt)


def test_measured_data_as_options(sample_df):
    """Test global and per-panel measured_data_as configurations ('stars', 'lines', 'dotted_lines')."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ext_data_path = os.path.join(tmpdir, "meas.csv")
        ext_df = pd.DataFrame({
            "depth_cm": [0.0, 10.0],
            "so4_pw": [28.0, 15.0],
            "hs_pw": [0.0, 5.0],
        })
        ext_df.to_csv(ext_data_path, index=False)

        layout_content = f"""
comparison_data = "{os.path.basename(ext_data_path)}"
measured_data_as = "stars"

species_mapping = {{
    "z": ["depth_cm", "cm", "m"],
    "SO4": ["so4_pw", "mmol/L", "mmol/L"],
    "HS": ["hs_pw", "mmol/L", "mmol/L"],
}}

liquid_panel_1 = liquid_species({{
    "species": ["SO4"],
    "units": "mmol/L",
}})

liquid_panel_2 = liquid_species({{
    "species": ["HS"],
    "units": "mmol/L",
    "measured_data_as": "lines",
}})

plot_panels = [
    [liquid_panel_1],
    [liquid_panel_2],
]
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(sample_df, layout_path)
        
        # Panel 1 should inherit global measured_data_as = 'stars'
        p1 = plt_desc["first_subplot"]
        ext_so4 = p1["left"][1]
        assert ext_so4[3]["linestyle"] == "None"
        assert ext_so4[3]["marker"] == "*"

        # Panel 2 should override with measured_data_as = 'lines'
        p2 = plt_desc["second_subplot"]
        ext_hs = p2["left"][1]
        assert ext_hs[3]["linestyle"] == "-"


def test_positional_default_left_and_subsequent_right(sample_df):
    """Test that the first plot object in a panel defaults to 'left' and subsequent objects default to 'right'."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create an extra isotope column in sample_df
        df_test = sample_df.copy()
        df_test["d13C_DIC"] = -10.0

        layout_content = """
isotopes_1 = isotopes({
    "species": ["d34S_SO4"],
})

isotopes_2 = isotopes({
    "species": ["d13C_DIC"],
})

solid_species_1 = solid_species({
    "species": ["FeS"],
    "units": "wt%",
    "relative_to": "Fe",
})

liquid_species_1 = liquid_species({
    "species": ["SO4"],
})

plot_panels = [
    [isotopes_1, isotopes_2],       # First defaults to left, second defaults to right1
    [solid_species_1, liquid_species_1], # Solid defaults to left, liquid defaults to right1
]
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(df_test, layout_path)

        p1 = plt_desc["first_subplot"]
        assert len(p1["left"]) == 1
        assert "d34S_SO4" in p1["left"][0][1]
        assert "right1" in p1
        assert len(p1["right1"]) == 1
        assert "d13C_DIC" in p1["right1"][0][1]

        p2 = plt_desc["second_subplot"]
        assert len(p2["left"]) == 1
        assert "FeS" in p2["left"][0][1]
        assert "right1" in p2
        assert len(p2["right1"]) == 1
        assert "SO$_{4}$" in p2["right1"][0][1]


def test_palette_repeats_colors_with_dashed_lines_after_ten_species():
    """Verify colors repeat with dashed (then dash-dot) lines beyond 10 species."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.linspace(0, 1, 20)
    data = {"z": z, "phi": 0.8 * np.ones_like(z)}
    species_names = [f"S{i}" for i in range(22)]
    for i, sp in enumerate(species_names):
        data[f"c_{sp}"] = np.full_like(z, float(i + 1))
    data["f_S10"] = np.full_like(z, 1e-7)
    data["d34S_S10"] = np.full_like(z, 20.0)
    df = pd.DataFrame(data)

    with tempfile.TemporaryDirectory() as tmpdir:
        layout_content = f"""
liquid_species = {{
    "scale": "linear",
    "species": {species_names!r},
}}
reaction_rates = {{
    "species": ["S10"],
}}
isotopes = {{
    "species": ["d34S_S10"],
}}
"""
        layout_path = os.path.join(tmpdir, "plot_layout.py")
        with open(layout_path, "w") as f:
            f.write(layout_content)

        plt_desc = load_layout_from_file(df, layout_path)
        liq_series = plt_desc["first_subplot"]["left"]
        assert len(liq_series) == 22

        for k in range(10):
            assert liq_series[k][2]["linestyle"] == "-"
            assert liq_series[10 + k][2]["linestyle"] == "--"
            assert liq_series[10 + k][2]["color"] == liq_series[k][2]["color"]

        for k in range(2):
            assert liq_series[20 + k][2]["linestyle"] == "-."
            assert liq_series[20 + k][2]["color"] == liq_series[k][2]["color"]

        # Related rate and isotope series share both color and dashed linestyle with S10
        s10_style = liq_series[10][2]
        rate_s10_style = plt_desc["second_subplot"]["left"][0][2]
        iso_s10_style = plt_desc["third_subplot"]["left"][0][2]
        assert rate_s10_style["color"] == s10_style["color"]
        assert rate_s10_style["linestyle"] == "--"
        assert iso_s10_style["color"] == s10_style["color"]
        assert iso_s10_style["linestyle"] == "--"

        # Rendered matplotlib lines match solid (0..9) and dashed (10..19)
        fig, axes = plot(
            df,
            display_length=1.0,
            outfile=os.path.join(tmpdir, "out.pdf"),
            show=False,
            plot_description=plt_desc,
            keep_open=True,
        )
        try:
            lines = axes[0].get_lines()
            assert len(lines) == 22
            for k in range(10):
                assert lines[k].get_linestyle() == "-"
                assert lines[10 + k].get_linestyle() == "--"
                assert lines[10 + k].get_color() == lines[k].get_color()
        finally:
            plt.close(fig)

        # Explicit linestyle override (without color override) is preserved
        override_layout = f"""
colormap_override = {{
    "S11": {{"linestyle": ":"}},
}}
liquid_species = {{
    "scale": "linear",
    "species": {species_names!r},
}}
"""
        override_path = os.path.join(tmpdir, "plot_layout_override.py")
        with open(override_path, "w") as f:
            f.write(override_layout)

        override_desc = load_layout_from_file(df, override_path)
        assert override_desc["first_subplot"]["left"][11][2]["linestyle"] == ":"







