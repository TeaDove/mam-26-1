# Lab 2 - Ground-plane projection and rotating 3D object

[Assignment](https://github.com/sadekovlar/cv_book/blob/master/homework/homework-2.pdf)

Use the outdoor path video selected for its visible ground plane and space for the projected objects.

1. Load Lab 1 intrinsics and configure camera orientation and translation for this scene.
2. Implement ground-plane lines at Z = 0 using the reference task_1 geometry.
3. Use Object3d and QuaternionRotate from task_4 for the rotating 3D object.
4. Combine the original renderers in a SeasonReader subclass; tune the permitted pose and object parameters.
5. Save the rendered video and representative frames.
6. Prepare a PDF with a title page, K/D/r/t, the coordinate conventions, rotation, screenshots, and conclusions.

The selected input is .local/data/lab-2/scene.mp4, approximately 8.68 seconds.
Reference implementations are Module_1a/task_1.py and Module_1a/task_4.py in the local course snapshot.

Acceptance requires both overlays in the same output, perspective consistent with the ground,
visible 3D rotation, a playable video, and a PDF with representative results.
The corridor camera height belongs to Lab 4. Determine the outdoor scene pose separately.

The complete scene calibration is saved in scene.yml. The 1.60 m outdoor camera height is an estimate.
