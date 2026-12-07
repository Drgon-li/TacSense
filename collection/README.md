# TacSense MuJoCo collection

The scene uses a fixed tactile pad and a controlled probe. Each of the 96 taxels aggregates the normal-force readings from four compliant MuJoCo spheres. Geometry is generated from code, with the established 8-column, 12-row layout and 1.2 mm pitch.

From the V5 workspace root:

```bash
python -m pip install ./main ./collection
tacsense-collect --preset load-release --seed 0 --output example.h5
```

In a checkout of the standalone collection branch, install the matching TacSense package first, then the collector:

```bash
python -m pip install 'tacsense @ git+https://github.com/Drgon-li/TacSense.git@v5.0.0#subdirectory=main'
python -m pip install .
```

Presets are `load-release`, `translate` and `rotate`. They cover a loading and release cycle, lateral movement during contact, and rotation of a non-axisymmetric probe. The collector records tactile data and independent simulator signals. These presets report controlled motion and contact evidence. There is no inferred slip or rolling label in this example format.

The three runnable presets are the starter subset. The formal V4.1 dataset includes 30 historical collection protocols (D00–D29), including impacts, partial contact, multi-contact, slip transitions, rolling, contact loss and recovery. The companion dataset supplies the formal A–D targets and validity masks. The paper's collection videos show examples from that formal campaign.

The collector code and project-owned procedural scene definitions are licensed under [Apache-2.0](LICENSE). Dependencies retain their own licenses.

The HDF5 output includes `tactile [T,96]` in N, `valid [T,96]`, `timestamps_s [T]`, generated XML and separate simulation evidence. A measured quality check covers contact and release, finite tactile values, sidewall fraction, solver overlap, sampled bottom-out and backing contact. The compact collector provides a reproducible way to obtain valid model inputs. The published training data use the historical formal collection protocols and task labels.
