# ADR-0004: MetaHuman retarget in the app and a hand-written FBX writer

**Date:** 2026-12-08
**Status:** Accepted (the spike it depended on has run)
**Deciders:** Project owner

## Context

The app retargets to the MetaHuman body skeleton before output, so the exported animation
plays on any MetaHuman with no retargeting in the engine. Two things were unknown: whether
a mapping from the MHR body model to the MetaHuman skeleton holds up without clean-up in
the engine, and how to write FBX without the Autodesk SDK (proprietary) or Blender (GPL).

A spike answered both against a rule fixed beforehand. Synthetic MHR poses (rest, arms
down, arm forward, arm overhead, bent elbow, deep squat, torso twist, head turn and a walk
cycle) were retargeted, written as FBX and imported into Unreal Engine 5.8:

- the import reported 0 errors and 0 warnings, and the animation played on the MetaHuman
  body mesh with no retarget asset;
- the direction of every main limb segment read back from Unreal was within 0.4° of the
  source pose (the limit was 5°);
- rendered images showed no collapsed, twisted or mirrored limb, with the character's own
  post-process blueprint driving the twist and corrective joints.

## Decision

**Retarget.** Each mapped MetaHuman bone takes the world rotation of its MHR joint, through
a fixed per-bone alignment built from the two rest skeletons. The alignment uses the bone's
direction and a second axis (the elbow plane for arms, the palm width for hands, world
forward for the spine and legs), so twist is defined. Each limb bone then takes its
direction from the solved joint positions and its twist from the joint's rotation, because
some MHR chords span more than one joint (the foot). The spine, which has four joints in
MHR and five in MetaHuman, follows the MHR spine curve. Translation is keyed on `pelvis`
only, scaled by the ratio of hip heights so the feet stay on the floor. Every other bone
keeps the MetaHuman rest translation, so proportions stay the character's own.

The MHR rest skeleton is the performer's own, not a neutral one. MHR's scale parameters
change leg length and can turn a joint's rest rotation, so a neutral rest skeleton would
leave a long-legged performer's character floating. The solver writes the performer's rest
positions and rotations into the take, standing on the floor, and the retarget builds its
alignments, the hip-height ratio and the reference for pelvis motion from them. Only the
main chain is written (64 bones including fingers). Twist, corrective and bulge joints are
left to the character's post-process blueprint.

**FBX.** The app writes ASCII FBX 7.4 itself: limb nodes with XYZ Euler rotation and no
pre-rotation, one animation stack, and curves keyed on whole frames. The file declares
Unreal's own axis system (Z up, right-handed, centimetres), so the importer applies no
conversion. No bind pose is written; the import uses the first frame as the reference.

**Frame rate.** Unreal 5.8 stores an FBX file's frame rate as a whole number, so a
29.97 fps file is refused or resampled wrongly. For the Unreal FBX target, the exporter
resamples a take at 24000/1001, 30000/1001 or 60000/1001 to 24, 30 or 60 fps by
interpolating poses. The take keeps its own rate, and the animation keeps its true
length.

**MetaHuman rest pose.** The retarget needs the names, parents and rest transforms of
those 64 bones. That is Epic's data, so it is not committed to this repository. The app
reads it once from the user's own Unreal Engine install, by running the editor without a
window, and keeps the result in the app's data folder.

**MHR skeleton.** The joint names and parents of the MHR skeleton ship with the app. They
are derived from the MHR assets, which are Apache 2.0, and are credited in `NOTICE`.

## Consequences

- ✅ No proprietary or GPL component in the export path, and no dependency at all for FBX.
- ✅ The writer controls rotation order, axes and key times exactly, which is what made
  the import clean.
- ✅ No Epic content is redistributed.
- ❌ The first export needs Unreal Engine 5.8 on the same PC and takes about half a minute
  longer while the skeleton is read. A solve server gets the skeleton file from the PC.
- ❌ If Epic changes the MetaHuman skeleton, the skeleton is read again and the mapping is
  re-tested. The mapping is tested on one body type so far.
- ❌ One animation cannot fit every body height. Limb lengths stay each character's own,
  but Unreal applies the pelvis motion unscaled, so on a character much taller or shorter
  than the reference body the feet float or sink in a deep squat by a few centimetres.
- ❌ Not yet tested with real solver output, which is noisier than the synthetic poses.

## Alternatives considered

1. Autodesk FBX SDK — rejected. Proprietary, and its Python bindings cannot be a
   dependency of an Apache 2.0 app.
2. Blender as the exporter — rejected. GPL.
3. Assimp's FBX exporter — rejected. No control of rotation order or pre-rotation, and
   incomplete animation support.
4. Commit the MetaHuman rest pose to the repository — not taken. It would remove the need
   for Unreal at first export, but it redistributes Epic's data. It can be revisited if
   the licence position is confirmed.
5. Retarget in the engine with an IK Retargeter — rejected by the binding decision that
   the app retargets before output.
