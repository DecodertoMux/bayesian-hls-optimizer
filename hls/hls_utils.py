import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from collections import defaultdict

from hlsfactory.framework import Design


# Copied and adapted from opt_dsl_frontend.py
class ArrayPartition:
    def __init__(self, array_settings: str) -> None:
        setting_lists = array_settings.split(",")
        self.num_of_directives = int(setting_lists[1])
        self.factors = [f.strip() for f in setting_lists[2].strip("[]").split()]
        self.arr_types = [t.strip() for t in setting_lists[3].strip("[]").split()]
        self.directives: List[str] = []

    def append_directives(self, line: str) -> None:
        self.directives.append(line)

    def get_directives(self) -> List[str]:
        return self.directives


class LoopOptParameter:
    def __init__(self, line: str):
        parts = [p.strip() for p in line.split(",")]
        self.id: str = parts[0]
        self.name: str = parts[1]
        self.pipeline: bool = "pipeline" in parts[2]
        self.unroll: bool = "unroll" in parts[3]
        self.unroll_factors: List[str] = (
            [f.strip("[]") for f in parts[4].strip("[]").split()]
            if len(parts) > 4 and parts[4]
            else []
        )


class LoopOpt:
    def __init__(self, loop_settings_line: str):
        parts = loop_settings_line.split(",")
        self.num_of_parameters = int(parts[1])
        self.num_of_directives = int(parts[2])
        self.parameter_line_strs: List[str] = []  # Store raw strings
        self.parsed_parameters: List[LoopOptParameter] = []
        self.directives: List[str] = []

        self.rectangularized_unroll_factors: List[str] = []
        self.unique_loop_names: Set[str] = set()

    def append_parameter_line_str(self, line_str: str):
        self.parameter_line_strs.append(line_str)
        param = LoopOptParameter(line_str)
        self.parsed_parameters.append(param)
        self.unique_loop_names.add(param.name)

    def finalize_parameters(self):
        master_unroll_set: Set[str] = set()
        parameter_specific_unroll_factor_sets: List[Set[str]] = []

        for p_line_str in self.parameter_line_strs:
            param = LoopOptParameter(
                p_line_str
            )  # Re-parse to ensure clean state for this logic
            if param.unroll and param.unroll_factors:
                current_factors = set(param.unroll_factors)
                master_unroll_set.update(current_factors)
                parameter_specific_unroll_factor_sets.append(current_factors)
            elif (
                param.unroll and not param.unroll_factors
            ):  # 'unroll' keyword present but no factors
                parameter_specific_unroll_factor_sets.append(set())

        # Warning for rectangularization
        # If there are multiple distinct sets of unroll factors specified across parameter lines,
        # or if any parameter line's factors are a proper subset of the master set.
        warn_rectangularization = False
        if (
            len(parameter_specific_unroll_factor_sets) > 0
        ):  # Only if unroll is mentioned
            # Check if all specified factor sets are identical to the master set
            # (ignoring lines that didn't specify unroll or had no factors for it)
            num_distinct_non_empty_sets = len(
                set(
                    tuple(sorted(list(s)))
                    for s in parameter_specific_unroll_factor_sets
                    if s
                )
            )
            if num_distinct_non_empty_sets > 1:
                warn_rectangularization = True
            elif num_distinct_non_empty_sets == 1:
                # Check if this single distinct set is different from the master_unroll_set
                # (this can happen if some lines had unroll factors and others didn't, leading to a combined master set)
                first_non_empty_set = next(
                    (s for s in parameter_specific_unroll_factor_sets if s), None
                )
                if first_non_empty_set and first_non_empty_set != master_unroll_set:
                    warn_rectangularization = True

            # Another condition: if any line specified unroll factors, but the master set is larger
            # due to combination with other lines.
            if not warn_rectangularization:  # Avoid double warning
                for s in parameter_specific_unroll_factor_sets:
                    if s and s != master_unroll_set:
                        warn_rectangularization = True
                        break

        if warn_rectangularization:
            print(
                f"Warning: LoopOpt object is being rectangularized. "
                f"Unroll options are combined across its parameter lines. "
                f"Combined factors for this LoopOpt block: {sorted(list(master_unroll_set), key=lambda x: int(x) if x.isdigit() else float('inf'))}"
            )

        if not master_unroll_set and any(p.unroll for p in self.parsed_parameters):
            # If 'unroll' keyword was present but no factors were ever specified, default to allowing unroll by 1 (no unroll)
            # This case is subtle. If unroll is an option, "1" should be available.
            # The choice generation logic will add "1" anyway.
            pass

        self.rectangularized_unroll_factors = sorted(
            list(master_unroll_set),
            key=lambda x: int(x) if x.isdigit() else float("inf"),
        )

    def append_directives(self, line: str):
        self.directives.append(line)

    def get_directives(self) -> List[str]:
        return self.directives


def parse_hls_template(
    src_template_fp: Path,
) -> Tuple[List[ArrayPartition], List[LoopOpt], str]:
    array_partition_object_lists: List[ArrayPartition] = []
    loop_opt_object_lists: List[LoopOpt] = []
    static_lines = ""

    if not src_template_fp.exists():
        # print(f"Warning: Template file {src_template_fp} not found.")
        return array_partition_object_lists, loop_opt_object_lists, static_lines

    lines = src_template_fp.read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("#") or line.strip() == "":
            i += 1
            continue

        if line.strip().startswith("array_partition"):
            array_partition_object = ArrayPartition(line.strip())
            for _x in range(array_partition_object.num_of_directives):
                i += 1
                if i < len(lines):
                    array_partition_object.append_directives(lines[i])
            array_partition_object_lists.append(array_partition_object)
            i += 1
            continue

        if line.strip().startswith("loop_opt"):
            loop_opt_object = LoopOpt(line.strip())
            for _x in range(loop_opt_object.num_of_parameters):
                i += 1
                if i < len(lines):
                    loop_opt_object.append_parameter_line_str(lines[i])

            for _x in range(loop_opt_object.num_of_directives):
                i += 1
                if i < len(lines):
                    loop_opt_object.append_directives(lines[i])

            loop_opt_object.finalize_parameters()  # Process parameters for rectangularization
            loop_opt_object_lists.append(loop_opt_object)
            i += 1
            continue

        static_lines += line + "\n"
        i += 1

    return array_partition_object_lists, loop_opt_object_lists, static_lines


class DesignSpace:
    def __init__(self, design: Design, custom_opt_template: Optional[Path] = None):
        self.design = design
        self.opt_template_fp = (
            custom_opt_template
            if custom_opt_template
            else self.design.dir / "opt_template.tcl"
        )

        (
            self.array_partition_object_lists,
            self.loop_opt_object_lists,
            self.static_lines,
        ) = parse_hls_template(self.opt_template_fp)

    def choices(self) -> Dict[str, Dict[str, Any]]:
        choices_dict: Dict[str, Dict[str, Any]] = {}

        # Array Partition Choices
        for i, ap_obj in enumerate(self.array_partition_object_lists):
            # Factor choice
            unique_factors = sorted(
                list(set(ap_obj.factors)),
                key=lambda x: int(x) if x.isdigit() else float("inf"),
            )
            if len(unique_factors) > 1:
                choices_dict[f"array_part_{i}_factor"] = {
                    "options": unique_factors,
                    "ordered": True,
                }

            # Type choice
            unique_types = sorted(list(set(ap_obj.arr_types)))
            if len(unique_types) > 1:
                choices_dict[f"array_part_{i}_type"] = {
                    "options": unique_types,
                    "ordered": False,
                }

        # Loop Optimization Choices
        for j, loop_obj in enumerate(self.loop_opt_object_lists):
            # Unroll factor options for this entire LoopOpt block
            # Ensure "1" is an option for "no unroll" or "unroll by 1"
            base_unroll_options = ["1"] + [
                f for f in loop_obj.rectangularized_unroll_factors if f != "1"
            ]
            # Remove duplicates and sort numerically
            final_unroll_options = sorted(
                list(set(base_unroll_options)),
                key=lambda x: int(x) if x.isdigit() else float("inf"),
            )

            for loop_name in sorted(list(loop_obj.unique_loop_names)):
                # Unroll factor choice for this specific loop_name
                if len(final_unroll_options) > 1:
                    choices_dict[f"loop_opt_{j}_{loop_name}_unroll_factor"] = {
                        "options": final_unroll_options,
                        "ordered": True,
                    }

                # Pipeline choice for this specific loop_name (always offer on/off)
                choices_dict[f"loop_opt_{j}_{loop_name}_pipeline"] = {
                    "options": ["pipeline_off", "pipeline_on"],
                    "ordered": False,  # Binary choice, typically treated as categorical
                }
        return choices_dict

    def make_designs(self, configurations: List[Dict[str, str]]) -> List[Design]:
        new_designs: List[Design] = []

        for config_dict in configurations:
            opt_tcl_source = self.static_lines + "\n"

            # Apply Array Partition Directives
            for i, ap_obj in enumerate(self.array_partition_object_lists):
                chosen_factor = config_dict.get(
                    f"array_part_{i}_factor",
                    ap_obj.factors[0] if ap_obj.factors else "1",
                )

                # If only one type, it's not in choices_dict, so get it from ap_obj
                chosen_type = config_dict.get(
                    f"array_part_{i}_type",
                    ap_obj.arr_types[0] if ap_obj.arr_types else None,
                )

                assert isinstance(
                    chosen_factor, str
                ), f"Expected string for factor, got {type(chosen_factor)}"
                assert (
                    isinstance(chosen_type, str) or chosen_type is None
                ), f"Expected string or None for type, got {type(chosen_type)}"

                if chosen_factor.strip() == "1":  # Skip if factor is 1
                    continue

                for directive_template in ap_obj.get_directives():
                    line = directive_template.replace("[factor]", chosen_factor)
                    if chosen_type:  # chosen_type might be None if arr_types was empty
                        line = line.replace("[type]", chosen_type)
                    opt_tcl_source += line + "\n"

            opt_tcl_source += "\n"

            # Apply Loop Optimization Directives
            for j, loop_obj in enumerate(self.loop_opt_object_lists):
                pipeline_directive_templates = [
                    d
                    for d in loop_obj.get_directives()
                    if "set_directive_pipeline" in d
                ]
                unroll_directive_templates = [
                    d for d in loop_obj.get_directives() if "set_directive_unroll" in d
                ]

                for loop_name in sorted(list(loop_obj.unique_loop_names)):
                    # Get chosen unroll factor. Default to "1" if not in config (e.g., if choice wasn't made because only "1" was an option)
                    chosen_unroll_factor = config_dict.get(
                        f"loop_opt_{j}_{loop_name}_unroll_factor", "1"
                    )
                    assert isinstance(
                        chosen_unroll_factor, str
                    ), f"Expected string for unroll factor, got {type(chosen_unroll_factor)}"
                    assert (
                        chosen_unroll_factor.isdigit() or chosen_unroll_factor == "1"
                    ), f"Invalid unroll factor: {chosen_unroll_factor}"

                    # Get chosen pipeline status. Default to "pipeline_off"
                    chosen_pipeline_str = config_dict.get(
                        f"loop_opt_{j}_{loop_name}_pipeline", "pipeline_off"
                    )
                    apply_pipeline = chosen_pipeline_str == "pipeline_on"
                    assert chosen_pipeline_str in [
                        "pipeline_off",
                        "pipeline_on",
                    ], f"Invalid pipeline choice: {chosen_pipeline_str}"

                    if apply_pipeline:
                        for template in pipeline_directive_templates:
                            line = template.replace("[name]", loop_name)
                            opt_tcl_source += line + "\n"

                    if chosen_unroll_factor.strip() != "1":
                        for template in unroll_directive_templates:
                            line = template.replace("[name]", loop_name)
                            line = line.replace("[factor]", chosen_unroll_factor)
                            opt_tcl_source += line + "\n"
                opt_tcl_source += "\n"

            opt_source_hash = hashlib.md5(opt_tcl_source.encode("utf-8")).hexdigest()
            new_design_name = f"{self.design.name}_ds_cfg_{opt_source_hash[:8]}"

            new_design = self.design.copy_and_rename_to_new_parent_dir(
                new_design_name,
                self.design.dir.parent,  # Use the same parent directory as the original design
            )

            (new_design.dir / "opt.tcl").write_text(opt_tcl_source)
            (new_design.dir / "opt_config.json").write_text(
                json.dumps(config_dict, indent=4)
            )

            new_designs.append(new_design)

        return new_designs
