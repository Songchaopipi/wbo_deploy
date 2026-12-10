"""Bind physical execution to the exact ten-clip C++/DDS simulation evidence."""
import hashlib
import json
from pathlib import Path


def validate_cpp_report(bundle, metadata=None, report_path=None, *, controller_path=None):
    bundle=Path(bundle)
    if metadata is None:
        metadata=json.loads((bundle/'params/config.json').read_text())
    path=Path(report_path) if report_path else bundle/metadata.get('validation_report_file','params/lifecycle_validation.json')
    if not path.is_file():
        raise ValueError('Physical DDC execution requires the exact checkpoint to pass all ten actual C++/DDS lifecycle trials; attach the validation report before --real-robot')
    report=json.loads(path.read_text())
    required={'schema':'ddc_cpp_lifecycle_validation_v1','backend':'cpp_loopback_dds',
        'telemetry_schema':'ddc_lifecycle_telemetry_v1','num_clips':10,'success_count':10,
        'command_guards_enabled':True,'reference_pose_freeze_used':False,'hardware_used':False}
    for key,value in required.items():
        if key not in report or report[key]!=value:
            raise ValueError(f'Actual C++ lifecycle evidence failed: {key}={report.get(key)!r}, expected {value!r}')
    for key in ('checkpoint_sha256','policy_sha256','motion_manifest_sha256','selection_sha256',
                'controller_sha256','simulator_sha256'):
        expected=metadata.get(key)
        if not expected or report.get(key)!=expected:
            raise ValueError(f'C++ lifecycle report belongs to different artifacts: {key}')
    manifest_path=bundle/'bundle_manifest.json'
    if manifest_path.is_file():
        manifest=json.loads(manifest_path.read_text())
        if report['simulator_sha256']!=manifest.get('simulator_sha256'):
            raise ValueError('C++ lifecycle report used a different native simulator')
    if controller_path is not None and hashlib.sha256(Path(controller_path).read_bytes()).hexdigest()!=report['controller_sha256']:
        raise ValueError('C++ lifecycle report used a different controller executable')
    selected=metadata.get('selected_clips',[]);clips=report.get('clips',[])
    names=[entry.get('clip') for entry in clips]
    if len(selected)!=10 or len(set(selected))!=10 or len(names)!=10 or set(names)!=set(selected):
        raise ValueError('C++ lifecycle report must cover exactly the ten selected motions')
    if any(entry.get('success') is not True or entry.get('failures') for entry in clips):
        raise ValueError('At least one selected C++ lifecycle motion failed')
    native = Path(__file__).resolve().parents[2] / 'native'
    direct = bundle.resolve() == native.parent/'single_support/policies/swinglinks3_24000_all1800_selected10'
    if direct and report.get('acceptance_revision') != 'holosoma_stable_stand_v1':
        raise ValueError('24k requires measured Holosoma standing qualification')
    if report.get('acceptance_revision') == 'holosoma_stable_stand_v1':
        profile = native.parent/'single_support/controller_24000.yaml' if direct else native/'config/ddc_wbo_recovery/controller.yaml'
        if direct:
            table = native.parent/'single_support/latest24000_top10.tsv'
            if hashlib.sha256(table.read_bytes()).hexdigest() != report.get('selection_table_sha256'):
                raise ValueError('24k selection table differs from the qualified trials')
        for key, artifact in (
                ('profile_sha256', profile),
                ('standing_policy_sha256', native/'config/policy/holosoma_g1_ppo/policy.onnx')):
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != report.get(key):
                raise ValueError(f'Standing lifecycle evidence belongs to a different {key}')
        if any(not isinstance(entry.get('physical_stand_hold_s'), (int, float))
               or not entry['physical_stand_hold_s'] >= 3.0
               or entry.get('terminal_rule') != report['acceptance_revision'] for entry in clips):
            raise ValueError('Measured stable Holosoma return evidence is incomplete')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if metadata.get('validation_report_sha256') and metadata['validation_report_sha256']!=digest:
        raise ValueError('C++ lifecycle report checksum changed')
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--controller', type=Path, required=True)
    args = parser.parse_args()
    try:
        validate_cpp_report(args.bundle, controller_path=args.controller)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"DDC hardware validation failed: {error}\n")
    print('DDC hardware lifecycle evidence verified')
