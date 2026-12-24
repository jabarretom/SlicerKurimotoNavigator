"""Kurimoto Navigator v0.9.0 — local, single-target workflow for Slicer 5.12.
Research prototype. Does not infer airway route or authorize a clinical procedure.
"""
import json
import os
import tempfile
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import qt
import ctk
import vtk
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule, ScriptedLoadableModuleWidget, ScriptedLoadableModuleLogic,
)

VERSION = "0.9.0"
TARGET_ATTRIBUTE = "KurimotoNavigator.Target"
SEED_ATTRIBUTE = "KurimotoNavigator.TrachealSeed"
VOLUME_ATTRIBUTE = "KurimotoNavigator.SourceVolumeID"


class KurimotoNavigator(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "Kurimoto Navigator"
        parent.categories = ["Pulmonology", "Segmentation"]
        parent.contributors = ["Jaime Barreto (Hospital Universitario de Santander)"]
        icon = Path(__file__).resolve().parent / "Resources" / "Icons" / "KurimotoNavigator.png"
        parent.icon = qt.QIcon(str(icon))
        self._installLocalIcon(icon)
        parent.acknowledgementText = (
            "Desarrollado por Jaime Barreto, neumólogo intervencionista, "
            "Hospital Universitario de Santander."
        )
        parent.helpText = (
            "Navegación endoluminal con fines académicos. No validado para uso clínico. "
            "Desarrollado por Jaime Barreto, neumólogo intervencionista, Hospital Universitario de Santander. "
            "Seleccione la TC y marque una única diana. Exporta volumen y coordenadas para revisión."
        )


    @staticmethod
    def _installLocalIcon(icon):
        # Local ZIP installations have no remote catalog artwork. Populate
        # only this extension's own icon cache when the registered extension
        # actually owns the executing module. Cosmetic failure is nonfatal.
        try:
            model=slicer.app.extensionsManagerModel()
            if model is None:return
            install=Path(model.extensionInstallPath("KurimotoNavigator")).resolve()
            desc=Path(model.extensionDescriptionFile("KurimotoNavigator")).resolve()
            if (install not in Path(__file__).resolve().parents
                or desc.name!="KurimotoNavigator.s4ext" or not desc.is_file()
                or desc.parent!=Path(model.extensionsInstallPath()).resolve()):
                return
            dest=desc.with_name("KurimotoNavigator-icon.png")
            if not dest.exists() or dest.read_bytes()!=icon.read_bytes():
                shutil.copyfile(icon,dest)
        except Exception:
            pass


class KurimotoNavigatorLogic(ScriptedLoadableModuleLogic):
    @staticmethod
    def position(volume, ras):
        if volume is None or volume.GetImageData() is None:
            raise ValueError("Seleccione una TC válida.")
        if volume.GetParentTransformNode():
            raise ValueError("La TC tiene una transformación externa. No se exportará.")
        ras = np.asarray(ras, dtype=float)
        if ras.shape != (3,) or not np.isfinite(ras).all():
            raise ValueError("Coordenadas inválidas.")
        matrix = vtk.vtkMatrix4x4()
        volume.GetRASToIJKMatrix(matrix)
        ijk = np.asarray(matrix.MultiplyPoint([*ras.tolist(), 1.0])[:3])
        dims = np.array(volume.GetImageData().GetDimensions())
        if np.any(ijk < -0.5) or np.any(ijk >= dims - 0.5):
            raise ValueError("El punto está fuera del volumen. Marque dentro de la TC.")
        nearest = np.floor(ijk + 0.5).astype(int)
        return ras, ijk, nearest

    @staticmethod
    def write_review(array, nearest, spacing, destination):
        from PIL import Image, ImageDraw
        x, y, z = nearest.tolist()
        sx, sy, sz = spacing
        # Slice coordinates remain in acquisition axes; only the preview is resized.
        panels = [
            ("Corte K (adquisición)", array[z, :, :], (x, y), (sx, sy)),
            ("Corte J (ortogonal)", array[::-1, y, :], (x, array.shape[0]-1-z), (sx, sz)),
            ("Corte I (ortogonal)", array[::-1, :, x], (y, array.shape[0]-1-z), (sy, sz)),
        ]
        box = 420
        canvas = Image.new("RGB", (3 * (box + 12) + 12, box + 62), "#111827")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), "KURIMOTO NAVIGATOR  |  Revisión de la diana (no es una ruta)", fill="white")
        for index, (label, plane, point, sp) in enumerate(panels):
            h, w = plane.shape
            factor = min(box/(w*sp[0]), box/(h*sp[1]))
            ww, hh = max(1, int(w*sp[0]*factor)), max(1, int(h*sp[1]*factor))
            pixels = np.uint8(np.clip((plane.astype(np.float32)+1250)/1500, 0, 1)*255)
            patch = Image.fromarray(pixels).resize((ww, hh),Image.Resampling.BILINEAR).convert("RGB")
            pd = ImageDraw.Draw(patch)
            px, py = (point[0]+.5)*ww/w, (point[1]+.5)*hh/h
            pd.ellipse((px-7,py-7,px+7,py+7),outline="#ff5555",width=2)
            left = 12 + index*(box+12)
            draw.text((left, 40), label, fill="white")
            canvas.paste(patch,(left+(box-ww)//2,58+(box-hh)//2))
        canvas.save(destination)

    def export_case(self, volume, ras, destination):
        ras, ijk, nearest = self.position(volume, ras)
        array = slicer.util.arrayFromVolume(volume)
        if array.ndim != 3:
            raise ValueError("Seleccione un volumen escalar tridimensional.")
        matrix = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(matrix)
        affine = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        base = Path(destination).expanduser().resolve()
        base.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="caso_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_", dir=base))
        try:
            with (folder / "volume.npz").open("wb") as f:
                np.savez(f, volume_kji=array, ijk_to_ras=affine)
            self.write_review(array, nearest, volume.GetSpacing(), folder / "review.png")
            x, y, z = nearest.tolist()
            m = dict(
                schema="kurimoto-target-v1", version=VERSION,
                coordinate_system="RAS (mm; +R +A +S)", array_axes="KJI",
                target_ras_mm=ras.tolist(), target_ijk=ijk.tolist(),
                target_voxel_ijk=nearest.tolist(),
                spacing_mm=list(volume.GetSpacing()),
                dimensions_ijk=list(volume.GetImageData().GetDimensions()),
                volume_file="volume.npz", review_file="review.png",
                target_voxel_value=float(array[z, y, x]),
                route_status="no_analizada", validated=False,
            )
            (folder / "target.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
            return folder, m
        except Exception:
            for filename in ("volume.npz", "target.json", "review.png"):
                (folder / filename).unlink(missing_ok=True)
            folder.rmdir()
            raise


class KurimotoNavigatorWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.logic = KurimotoNavigatorLogic()
        self.target = None
        self.target_observer = None
        self.seed_pending = None
        self.seed_observer = None
        self.placing = False
        self.previous_ras = None
        self.last_review = None
        self.last_case = None
        self.analysis_dir = None
        self.analysis_process = None
        self.analysis_running = False
        self.setup_process = None
        self.setup_running = False
        self.motor_ready = False
        self.setup_mode = None
        self.scene_observer = slicer.mrmlScene.AddObserver(slicer.mrmlScene.StartCloseEvent, self.onSceneClose)
        self.volumeSelector = slicer.qMRMLNodeComboBox()
        self.volumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volumeSelector.noneEnabled = True
        self.volumeSelector.addEnabled = False
        self.volumeSelector.removeEnabled = False
        self.volumeSelector.setMRMLScene(slicer.mrmlScene)
        self.volumeSelector.toolTip = "Serie pulmonar volumétrica del caso actual"

        form = qt.QFormLayout()
        form.addRow("TC pulmonar", self.volumeSelector)
        self.layout.addLayout(form)

        cover=qt.QLabel()
        cover.setPixmap(qt.QPixmap(str(Path(__file__).resolve().parent / "Resources" / "Icons" / "KurimotoNavigator.png")).scaled(74,74,qt.Qt.KeepAspectRatio,qt.Qt.SmoothTransformation))
        intro=qt.QLabel("Kurimoto Navigator " + VERSION + "\nNavegación endoluminal con fines académicos. No validado para uso clínico.\nDesarrollado por Jaime Barreto, neumólogo intervencionista, Hospital Universitario de Santander.")
        intro.wordWrap=True
        header=qt.QHBoxLayout()
        header.addWidget(cover)
        header.addWidget(intro,1)
        self.layout.addLayout(header)
        KurimotoNavigator._installLocalIcon(Path(__file__).resolve().parent / "Resources" / "Icons" / "KurimotoNavigator.png")
        self.targetLabel = qt.QLabel("Sin diana")
        self.targetLabel.wordWrap = True
        self.layout.addWidget(self.targetLabel)
        self.markButton = qt.QPushButton("1. Marcar / reemplazar diana")
        self.markButton.minimumHeight = 42
        self.layout.addWidget(self.markButton)
        self.cancelButton = qt.QPushButton("Cancelar marcación")
        self.layout.addWidget(self.cancelButton)
        self.jumpButton = qt.QPushButton("Volver a la diana")
        self.layout.addWidget(self.jumpButton)

        self.exportButton = qt.QPushButton("2. Preparar revisión local")
        self.exportButton.minimumHeight = 42
        self.layout.addWidget(self.exportButton)
        self.reviewButton = qt.QPushButton("Ver los tres cortes de la diana")
        self.layout.addWidget(self.reviewButton)
        self.reviewButton.connect("clicked()", self.onReview)
        self.seedLabel = qt.QLabel("Inicio: automático")
        self.seedLabel.wordWrap = True
        self.layout.addWidget(self.seedLabel)
        self.seedButton = qt.QPushButton("Marcar inicio traqueal (opcional)")
        self.seedButton.connect("clicked()", self.onMarkSeed)
        self.layout.addWidget(self.seedButton)
        self.clearSeedButton = qt.QPushButton("Usar inicio automático")
        self.clearSeedButton.connect("clicked()", self.onClearSeed)
        self.layout.addWidget(self.clearSeedButton)
        self.analysisButton = qt.QPushButton("3. Analizar con IA (local)")
        self.analysisButton.minimumHeight = 42
        self.layout.addWidget(self.analysisButton)
        self.stopAnalysisButton = qt.QPushButton("Detener análisis")
        self.layout.addWidget(self.stopAnalysisButton)
        self.resultButton = qt.QPushButton("4. Ver revisión anatómica")
        self.layout.addWidget(self.resultButton)
        self.display3DButton = qt.QPushButton("Mostrar máscara y eje en 3D")
        self.layout.addWidget(self.display3DButton)
        self.display3DButton.connect("clicked()", self.onShowModel)
        self.virtualButton = qt.QPushButton("5. Navegación endoluminal virtual")
        self.layout.addWidget(self.virtualButton)
        self.virtualButton.connect("clicked()", self.onVirtual)
        self.mapsButton = qt.QPushButton("6. Atlas de estaciones bronquiales")
        self.layout.addWidget(self.mapsButton)
        self.mapsButton.connect("clicked()", self.onMaps)
        self.anatomyButton = qt.QPushButton("7. Revisión anatómica y anotaciones")
        self.layout.addWidget(self.anatomyButton)
        self.anatomyButton.connect("clicked()", self.onAnatomy)
        self.analysisButton.connect("clicked()", self.onAnalyze)
        self.stopAnalysisButton.connect("clicked()", self.onStopAnalysis)
        self.resultButton.connect("clicked()", self.onAnalysisReview)
        self.analysisTimer = qt.QTimer()
        self.analysisTimer.setInterval(1000)
        self.analysisTimer.connect("timeout()", self.onAnalysisProgress)
        self.motorButton = qt.QPushButton("Configurar motor IA (primera instalación)")
        self.motorButton.connect("clicked()", self.onSetupMotor)
        self.layout.addWidget(self.motorButton)
        self.motorStatus = qt.QLabel("Motor IA: pendiente de comprobación")
        self.motorStatus.wordWrap = True
        self.layout.addWidget(self.motorStatus)
        self.motorLogButton = qt.QPushButton("Ver registro del motor IA")
        self.motorLogButton.connect("clicked()", self.onMotorLog)
        self.layout.addWidget(self.motorLogButton)
        self.folderButton = qt.QPushButton("Abrir carpeta de resultados / copiar ruta")
        self.folderButton.connect("clicked()", self.onResultFolder)
        self.layout.addWidget(self.folderButton)
        self.setupTimer = qt.QTimer()
        self.setupTimer.setInterval(1000)
        self.setupTimer.connect("timeout()", self.onSetupProgress)
        self.pathEdit = ctk.ctkPathLineEdit()
        self.pathEdit.filters = ctk.ctkPathLineEdit.Dirs
        default_cases = Path(qt.QDir.homePath()) / "KurimotoNavigator" / "casos_locales"
        try:
            default_cases.mkdir(parents=True, exist_ok=True)
        except OSError:
            default_cases = Path(qt.QDir.homePath())
        self.pathEdit.currentPath = str(default_cases)
        self.layout.addWidget(qt.QLabel("Carpeta local de casos (no se suben datos)"))
        self.layout.addWidget(self.pathEdit)
        self.status = qt.QLabel("Seleccione la TC. Marque únicamente el nódulo nuevo.")
        self.status.wordWrap = True
        self.layout.addWidget(self.status)
        warning = qt.QLabel("Investigación · no genera rutas verificadas ni indicaciones de biopsia.")
        warning.wordWrap = True
        self.layout.addWidget(warning)
        self.layout.addStretch(1)

        self.markButton.connect("clicked()", self.onMark)
        self.cancelButton.connect("clicked()", self.onCancel)
        self.jumpButton.connect("clicked()", self.onJump)
        self.exportButton.connect("clicked()", self.onExport)
        self.volumeSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onVolumeChanged)

        red = slicer.app.layoutManager().sliceWidget("Red")
        background = red.sliceLogic().GetBackgroundLayer().GetVolumeNode() if red else None
        if background is not None and background.IsA("vtkMRMLScalarVolumeNode"):
            self.volumeSelector.setCurrentNode(background)
        self.onVolumeChanged()
        self.startMotorCheck(False)

    def _normal_mouse(self):
        inode = slicer.app.applicationLogic().GetInteractionNode()
        inode.SetPlaceModePersistence(0)
        inode.SwitchToViewTransformMode()
        self.placing = False

    def _unobserve(self):
        if self.target is not None and self.target_observer is not None:
            self.target.RemoveObserver(self.target_observer)
        self.target_observer = None

    def _node_for_volume(self):
        volume = self.volumeSelector.currentNode()
        if volume is None:
            return None
        for node in slicer.util.getNodesByClass("vtkMRMLMarkupsFiducialNode"):
            if node.GetAttribute(TARGET_ATTRIBUTE) == "1" and node.GetAttribute(VOLUME_ATTRIBUTE) == volume.GetID():
                return node
        return None

    def _seed_node(self):
        volume = self.volumeSelector.currentNode()
        if volume is None:
            return None
        for node in slicer.util.getNodesByClass("vtkMRMLMarkupsFiducialNode"):
            if node.GetAttribute(SEED_ATTRIBUTE) == "1" and node.GetAttribute(VOLUME_ATTRIBUTE) == volume.GetID():
                return node
        return None

    def _seed_ras(self):
        node = self._seed_node()
        if node is None:
            return None
        if node.GetNumberOfControlPoints() != 1 or node.GetNthControlPointPositionStatus(0) != slicer.vtkMRMLMarkupsNode.PositionDefined:
            raise ValueError("El inicio manual no contiene un punto definido. Reemplácelo o use inicio automático.")
        ras = [0., 0., 0.]
        node.GetNthControlPointPositionWorld(0, ras)
        return ras

    def _discard_seed_pending(self, remove=True):
        node = self.seed_pending
        if node is not None:
            if self.seed_observer is not None:
                node.RemoveObserver(self.seed_observer)
            self.seed_pending = None
            self.seed_observer = None
            if remove:
                slicer.mrmlScene.RemoveNode(node)

    def onMarkSeed(self):
        volume = self.volumeSelector.currentNode()
        if volume is None or self.placing or self.analysis_running or self.setup_running:
            return
        if volume.GetParentTransformNode():
            self.status.text = "TC con transformación externa. No se marcará."
            return
        lm = slicer.app.layoutManager()
        for name in lm.sliceViewNames():
            sw = lm.sliceWidget(name)
            if sw is not None and sw.isVisible():
                background = sw.sliceLogic().GetBackgroundLayer().GetVolumeNode()
                if background is not None and background.GetID() != volume.GetID():
                    self.status.text = "La TC seleccionada no coincide con una vista activa."
                    return
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Kurimoto – Inicio traqueal")
        node.SetMaximumNumberOfControlPoints(1)
        node.CreateDefaultDisplayNodes()
        node.GetDisplayNode().SetSelectedColor(0.1, 0.85, 0.95)
        self.seed_pending = node
        self.seed_observer = node.AddObserver(slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self.onSeedDefined)
        self.placing = True
        selection = slicer.app.applicationLogic().GetSelectionNode()
        selection.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsFiducialNode")
        selection.SetActivePlaceNodeID(node.GetID())
        slicer.modules.markups.logic().StartPlaceMode(0)
        self.status.text = "En un corte axial de la tráquea por encima de la carina, marque su luz central con UN clic. No marque la diana otra vez."
        self._update()

    def onSeedDefined(self, caller, event):
        if caller != self.seed_pending or not self.placing:
            return
        self._normal_mouse()
        node = self.seed_pending
        try:
            if node.GetNumberOfControlPoints() != 1 or node.GetNthControlPointPositionStatus(0) != slicer.vtkMRMLMarkupsNode.PositionDefined:
                raise ValueError("No se definió un punto.")
            ras = [0., 0., 0.]
            node.GetNthControlPointPositionWorld(0, ras)
            volume = self.volumeSelector.currentNode()
            _, _, ijk = self.logic.position(volume, ras)
            x, y, z = ijk.tolist()
            hu = float(slicer.util.arrayFromVolume(volume)[z, y, x])
            if not np.isfinite(hu) or hu >= -500:
                raise ValueError("El punto no corresponde a aire de baja densidad. Revise la luz traqueal en la TC.")
            old = self._seed_node()
            node.SetNthControlPointLabel(0, "INICIO")
            node.SetAttribute(SEED_ATTRIBUTE, "1")
            node.SetAttribute(VOLUME_ATTRIBUTE, volume.GetID())
            node.SetLocked(True)
            self._discard_seed_pending(remove=False)
            if old is not None:
                slicer.mrmlScene.RemoveNode(old)
            self.analysis_dir = None
            self._removeResultNodes()
            self.status.text = "Inicio manual guardado. La diana no se ha modificado. Pulse 3 para analizar (se comprobará la máscara)."
        except Exception as exc:
            self._discard_seed_pending()
            self.status.text = "Inicio no aceptado: " + str(exc)
        self._update()

    def onClearSeed(self):
        if self.placing or self.analysis_running:
            return
        node = self._seed_node()
        if node is not None:
            slicer.mrmlScene.RemoveNode(node)
            self.analysis_dir = None
            self._removeResultNodes()
        self.status.text = "Inicio automático activado. La diana no se ha modificado."
        self._update()

    def _get_point(self):
        if self.target is None or self.target.GetNumberOfControlPoints() != 1:
            return None
        if self.target.GetNthControlPointPositionStatus(0) != slicer.vtkMRMLMarkupsNode.PositionDefined:
            return None
        ras = [0., 0., 0.]
        self.target.GetNthControlPointPositionWorld(0, ras)
        return ras

    def _update(self):
        volume = self.volumeSelector.currentNode()
        valid = False
        ras = self._get_point()
        if ras is not None and volume is not None:
            try:
                self.logic.position(volume, ras)
                valid = True
            except Exception:
                pass
        self.markButton.enabled = volume is not None and not self.placing and not self.analysis_running
        self.cancelButton.enabled = self.placing
        self.seedButton.enabled = valid and not self.placing and not self.analysis_running and not self.setup_running
        seed_node = self._seed_node()
        self.clearSeedButton.enabled = seed_node is not None and not self.placing and not self.analysis_running
        self.seedLabel.text = "Inicio: manual (comprobación pendiente en máscara)" if seed_node is not None else "Inicio: automático"
        self.jumpButton.enabled = valid and not self.placing
        self.exportButton.enabled = valid and not self.placing and not self.analysis_running
        self.volumeSelector.enabled = not self.placing and not self.analysis_running
        self.reviewButton.enabled = self.last_review is not None
        self.analysisButton.enabled = self.motor_ready and valid and self.last_case is not None and not self.analysis_running and not self.setup_running and not self.placing
        self.motorButton.enabled = not self.analysis_running and not self.setup_running
        self.folderButton.enabled = self.analysis_dir is not None and not self.analysis_running
        self.motorLogButton.enabled = hasattr(self, "setup_log") and self.setup_log.is_file()
        self.stopAnalysisButton.enabled = self.analysis_running
        virtual_ready = False
        completed = False
        if self.analysis_dir is not None and not self.analysis_running:
            try:
                info = json.loads((self.analysis_dir/"pipeline.json").read_text(encoding="utf-8"))
                completed = info.get("status")=="completed" and (self.analysis_dir/"review/revision.html").is_file()
                virtual_ready = completed and info.get("virtual_status")=="completed" and all((self.analysis_dir/rel).is_file() for rel in ("virtual/navegacion.html","virtual/mapas.html"))
            except Exception:
                pass
        self.resultButton.enabled = completed
        self.display3DButton.enabled = completed
        self.virtualButton.enabled = virtual_ready
        self.mapsButton.enabled = virtual_ready
        self.anatomyButton.enabled = virtual_ready and (self.analysis_dir/"virtual/revision_anatomica.html").is_file()
        if valid:
            self.targetLabel.text = "Diana RAS: " + ", ".join(f"{v:.2f}" for v in ras) + " mm"
        else:
            self.targetLabel.text = "Sin diana confirmada"

    def onVolumeChanged(self, *args):
        self._removeResultNodes()
        self._unobserve()
        self.target = self._node_for_volume()
        self.last_review = None
        self.last_case = None
        self.analysis_dir = None
        self._update()

    def onMark(self):
        volume = self.volumeSelector.currentNode()
        if volume is None:
            return
        if volume.GetParentTransformNode():
            self.status.text = "TC con transformación externa. No se cambia la escena."
            return
        lm = slicer.app.layoutManager()
        for name in lm.sliceViewNames():
            sw = lm.sliceWidget(name)
            if sw is not None and sw.isVisible():
                background = sw.sliceLogic().GetBackgroundLayer().GetVolumeNode()
                if background is not None and background.GetID() != volume.GetID():
                    self.status.text = "La TC seleccionada no coincide con una vista activa. No se marcará."
                    return
        self._unobserve()
        target = self._node_for_volume()
        if target is None:
            target = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Kurimoto – Diana")
            target.SetAttribute(TARGET_ATTRIBUTE, "1")
            target.SetAttribute(VOLUME_ATTRIBUTE, volume.GetID())
            target.SetMaximumNumberOfControlPoints(1)
        self.target = target
        self.previous_ras = self._get_point()
        self.last_review = None
        self.last_case = None
        self.analysis_dir = None
        self._removeResultNodes()
        target.SetLocked(False)
        target.RemoveAllControlPoints()
        target.CreateDefaultDisplayNodes()
        target.GetDisplayNode().SetSelectedColor(1.0, 0.25, 0.25)
        self.target = target
        self.target_observer = target.AddObserver(slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self.onPointDefined)
        self.placing = True
        selection = slicer.app.applicationLogic().GetSelectionNode()
        selection.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsFiducialNode")
        selection.SetActivePlaceNodeID(target.GetID())
        slicer.modules.markups.logic().StartPlaceMode(0)
        self.status.text = "Haga UN clic dentro del nódulo, en un corte de la TC."
        self._update()

    def onPointDefined(self, caller, event):
        if not self.placing:
            return
        self._normal_mouse()
        self._unobserve()
        ras = self._get_point()
        try:
            if ras is None:
                raise ValueError("No se definió un punto.")
            self.logic.position(self.volumeSelector.currentNode(), ras)
            self.target.SetNthControlPointLabel(0, "DIANA")
            self.target.SetLocked(True)
            self.status.text = "Diana guardada. No se han movido los cortes."
            self.previous_ras = None
        except Exception as exc:
            self._restore_previous()
            self.status.text = str(exc)
        self._update()

    def _restore_previous(self):
        if self.target is not None:
            self.target.RemoveAllControlPoints()
            if self.previous_ras is not None:
                self.target.AddControlPointWorld(vtk.vtkVector3d(*self.previous_ras))
                self.target.SetNthControlPointLabel(0,"DIANA")
                self.target.SetLocked(True)
        self.previous_ras = None

    def onCancel(self):
        if self.seed_pending is not None:
            self._normal_mouse()
            self._discard_seed_pending()
            self.status.text = "Marcación de inicio cancelada. Se conserva la diana."
            self._update()
            return
        self._normal_mouse()
        self._unobserve()
        self._restore_previous()
        self.status.text = "Marcación cancelada; se conserva la diana anterior si existía."
        self._update()

    def onJump(self):
        ras = self._get_point()
        if ras is not None:
            # False = offset only, don't recenter/pan the displayed image.
            slicer.modules.markups.logic().JumpSlicesToLocation(*ras, False)

    def onExport(self):
        ras = self._get_point()
        if ras is None:
            return
        self.status.text = "Preparando el volumen local…"
        self.exportButton.enabled = False
        slicer.app.processEvents()
        try:
            folder, manifest = self.logic.export_case(
                self.volumeSelector.currentNode(), ras, self.pathEdit.currentPath)
            self._removeResultNodes()
            self.last_review = folder / "review.png"
            self.last_case = folder
            self.analysis_dir = None
            self.status.text = f"Caso listo para revisión local:\n{folder}\nRuta: aún no analizada."
        except Exception as exc:
            self.status.text = f"No se pudo preparar el caso: {exc}"
        finally:
            self._update()

    def onReview(self):
        if self.last_review and self.last_review.is_file():
            self._open_local(self.last_review)

    @staticmethod
    def pythonSlicer():
        executable = "PythonSlicer.exe" if os.name == "nt" else "PythonSlicer"
        for folder in (Path(slicer.app.applicationDirPath()), Path(slicer.app.slicerHome)/"bin", Path(slicer.app.slicerHome), Path(slicer.app.applicationDirPath()).parent/"bin"):
            path=folder/executable
            if path.is_file() and (os.name=="nt" or os.access(path,os.X_OK)):return path
        raise FileNotFoundError("No se encontró PythonSlicer en esta instalación.")

    @staticmethod
    def engineDirectory():
        return Path(__file__).resolve().parent/"Resources"/"Engine"

    @staticmethod
    def configurePythonProcess(process):
        env = qt.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONNOUSERSITE", "1")
        env.remove("KURIMOTO_ENGINE_SITE")
        process.setProcessEnvironment(env)

    def onSetupMotor(self):
        if self.analysis_running or self.setup_running:return
        if not slicer.util.confirmYesNoDisplay("Se comprobarán e instalarán dependencias en su carpeta privada y se reutilizará o descargará el modelo oficial si hace falta. Internet y varios GB de espacio; no se envían datos clínicos. Abra Slicer con su usuario habitual, sin sudo. ¿Continuar?"):
            return
        self.startMotorCheck(True)

    def startMotorCheck(self, install):
        if self.analysis_running or self.setup_running:return
        self.motor_ready=False
        self.setup_mode="install" if install else "check"
        try:
            executable=self.pythonSlicer()
            if os.name == "nt":
                folder=Path(os.environ.get("LOCALAPPDATA") or qt.QDir.homePath())/"KurimotoNavigator"
            else:
                local=os.environ.get("XDG_DATA_HOME")
                base=Path(local) if local and Path(local).is_absolute() else Path.home()/".local"/"share"
                legacy=Path.home()/".local"/"share"
                if not (base/"KurimotoNavigator"/"motor-0.8.1").exists() and (legacy/"KurimotoNavigator"/"motor-0.8.1").is_dir():
                    base=legacy
                folder=base/"KurimotoNavigator"
            folder.mkdir(parents=True,exist_ok=True)
            self.setup_log=folder/("instalacion_motor.log" if install else "verificacion_motor.log")
            process=qt.QProcess()
            self.setup_process=process
            self.configurePythonProcess(process)
            process.setProcessChannelMode(qt.QProcess.MergedChannels)
            process.setStandardOutputFile(str(self.setup_log))
            process.connect("finished(int,QProcess::ExitStatus)",self.onSetupFinished)
            self.setup_running=True
            self.motorStatus.text="Motor IA: preparando instalación privada..." if install else "Motor IA: comprobando dependencias y modelo..."
            self._update()
            args=["-u",str(self.engineDirectory()/"KurimotoSetup.py")]
            if install:args.append("--install")
            process.start(str(executable),args)
            if not process.waitForStarted(3000):
                raise RuntimeError(str(process.errorString()))
            if self.setup_running:self.setupTimer.start()
        except Exception as exc:
            self.setup_running=False;self.setup_process=None
            self.motorStatus.text="Motor IA: no se pudo iniciar: "+str(exc)
            self._update()

    def motorLogTail(self):
        try:
            with self.setup_log.open("rb") as f:
                f.seek(max(0,self.setup_log.stat().st_size-65536))
                return f.read().decode("utf-8",errors="replace")
        except OSError:return ""

    def onSetupProgress(self):
        if not self.setup_running:return
        tail=self.motorLogTail()
        stages=[line.split("KURIMOTO_ETAPA:",1)[1] for line in tail.splitlines() if "KURIMOTO_ETAPA:" in line]
        if stages:self.motorStatus.text="Motor IA: "+stages[-1]
        if self.setup_process is not None and self.setup_process.state()==qt.QProcess.NotRunning:
            self.onSetupFinished(self.setup_process.exitCode())

    def onSetupFinished(self,code,*args):
        if not self.setup_running:return
        self.setupTimer.stop()
        self.setup_running=False
        tail=self.motorLogTail()
        self.motor_ready=(code==0 and any(line.strip()=="KURIMOTO_MOTOR_LISTO" for line in tail.splitlines()))
        if self.motor_ready:
            self.motorStatus.text="Motor IA comprobado: listo para análisis local."
        else:
            errors=[line.strip() for line in tail.splitlines() if line.startswith(("ERROR:","KURIMOTO_ERROR:","ModuleNotFoundError:","PermissionError:","ImportError:","RuntimeError:","FileNotFoundError:"))]
            # Prefer pip's actual failure over its generic CalledProcessError.
            specific=[line for line in errors if line.startswith("ERROR:")]
            detail=(specific[-1] if specific else errors[-1] if errors else "Compruebe el registro.")
            self.motorStatus.text="Motor IA no disponible. "+detail[:500]+" | Pulse Configurar motor IA o consulte el registro."
        self.setup_process=None
        self._update()

    def onMotorLog(self):
        if hasattr(self,"setup_log") and self.setup_log.is_file():
            try:
                if os.name=="nt":os.startfile(str(self.setup_log))
                else:qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(self.setup_log)))
            except Exception:
                qt.QApplication.clipboard().setText(str(self.setup_log))
                self.status.text="Ruta del registro copiada: "+str(self.setup_log)

    def onResultFolder(self):
        if self.analysis_dir is None:return
        folder=self.analysis_dir/"virtual"
        if not folder.is_dir():folder=self.analysis_dir
        if not folder.is_dir():
            self.status.text="Todavía no hay carpeta de resultados.";return
        qt.QApplication.clipboard().setText(str(folder))
        self.status.text="Ruta copiada. Abra navegacion.html, mapas.html o revision_anatomica.html manualmente en su navegador: "+str(folder)
        try:
            if os.name=="nt":os.startfile(str(folder))
            else:qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(folder)))
        except Exception:pass

    def onAnalyze(self):
        if self.analysis_running or self.setup_running or self.last_case is None or self.placing:
            return
        if not self.motor_ready:
            self.status.text="Motor IA no comprobado. Configure el motor primero.";return
        runner = self.engineDirectory() / "KurimotoPipeline.py"
        try:executable=self.pythonSlicer()
        except FileNotFoundError as exc:
            self.status.text=str(exc);return
        required = [runner, runner.parent/"KurimotoAirwayAI.py", runner.parent/"KurimotoCenterline.py", runner.parent/"KurimotoReview.py", runner.parent/"KurimotoFlythrough.py", runner.parent/"KurimotoEnvironment.py", runner.parent/"KurimotoSetup.py", executable]
        if not all(p.is_file() for p in required):
            self.status.text = "Faltan archivos del módulo integrado o PythonSlicer. Conserve todos los archivos de la carpeta."
            return
        seed_args = []
        try:
            volume = self.volumeSelector.currentNode()
            manifest = json.loads((self.last_case/"target.json").read_text(encoding="utf-8"))
            ras = self._get_point()
            if ras is None or not np.allclose(ras, manifest["target_ras_mm"], atol=0.01):
                raise ValueError("La diana cambió. Pulse 2 para preparar de nuevo el caso.")
            seed_ras = self._seed_ras()
            if seed_ras is not None:
                _, _, ijk = self.logic.position(volume, seed_ras)
                seed_args = ["--seed-kji", *map(str, ijk[::-1].tolist())]
        except Exception as exc:
            self.status.text = str(exc)
            return
        folder = self.last_case / ("analisis_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        self._removeResultNodes()
        self.analysis_dir = folder
        self.analysis_log = self.last_case / (folder.name + ".log")
        self.analysis_process = qt.QProcess()
        self.configurePythonProcess(self.analysis_process)
        self.analysis_process.setProcessChannelMode(qt.QProcess.MergedChannels)
        self.analysis_process.setStandardOutputFile(str(self.analysis_log))
        self.analysis_running = True
        self.status.text = "Iniciando análisis local; no vuelva a marcar la diana."
        self._update()
        self.analysis_process.start(str(executable), ["-u",str(runner),str(self.last_case),str(folder),*seed_args])
        if not self.analysis_process.waitForStarted(2000):
            self.analysis_running = False
            self.status.text = "No se pudo iniciar PythonSlicer: " + str(self.analysis_process.errorString())
            self.analysis_process = None
            self._update()
            return
        self.analysisTimer.start()

    def onAnalysisProgress(self):
        if not self.analysis_running:
            return
        try:
            with self.analysis_log.open("rb") as f:
                f.seek(max(0,self.analysis_log.stat().st_size-65536))
                text = f.read().decode("utf-8",errors="replace")
            stages = [line.split("KURIMOTO_ETAPA:",1)[1] for line in text.splitlines() if "KURIMOTO_ETAPA:" in line]
            if stages:
                self.status.text = stages[-1]
        except OSError:
            pass
        if self.analysis_process is not None and self.analysis_process.state() == qt.QProcess.NotRunning:
            self.onAnalysisFinished()

    def onAnalysisFinished(self, *args):
        self.analysisTimer.stop()
        self.analysis_running = False
        try:
            info = json.loads((self.analysis_dir/"pipeline.json").read_text(encoding="utf-8"))
            if info.get("status")=="completed" and (self.analysis_dir/"review/revision.html").is_file():
                self.status.text = f"Resultado experimental: eje {info['length_mm']:.1f} mm; separación distal {info['end_gap_mm']:.1f} mm. Semilla y anatomía sin validar."
                if info.get("virtual_status") == "completed":
                    self.status.text += " Visor y mapas disponibles (5 y 6)."
                else:
                    self.status.text += " Visor no completado: " + str(info.get("virtual_error","detenido o incompleto"))
            else:
                self.status.text = "Análisis no completado: " + str(info.get("error", "detenido o incompleto"))
                if info.get("error_code") == "auto_seed_missing":
                    self.status.text = "Inicio automático no encontrado. Use «Marcar inicio traqueal (opcional)» y luego pulse 3. No hace falta repetir la diana ni el paso 2."
                elif info.get("error_code") == "manual_seed_invalid":
                    self.status.text += " Revise o reemplace el inicio traqueal en la TC."
        except Exception:
            self.status.text = "Análisis detenido o incompleto. No hay ruta validada."
        self.analysis_process = None
        self._update()

    def onStopAnalysis(self):
        if self.analysis_running and self.analysis_process:
            self.analysis_process.kill()
            self.status.text = "Deteniendo análisis. Los resultados parciales no se considerarán completos."

    def _open_local(self, path):
        if not path.is_file():
            self.status.text = "No se encontró el visor local."
            return
        try:
            if os.name == "nt":
                # The shell uses the user's HTML association, not a fixed Chrome path.
                # Always show the path, even if ShellExecute reports success but the
                # browser does not appear (e.g. a broken association).
                qt.QApplication.clipboard().setText(str(path))
                self.status.text="Abriendo archivo local con navegador predeterminado. Ruta copiada: "+str(path)
                try:
                    os.startfile(str(path))
                except OSError:
                    if not qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(path))):
                        raise RuntimeError("No se abrió el navegador; use Abrir carpeta de resultados")
                return
            if __import__("sys").platform == "darwin":
                if not qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(path))):
                    raise RuntimeError("No se abrió el navegador predeterminado")
                return
            # The Linux browser must NOT inherit the Qt/LD_LIBRARY_PATH
            # added by the Slicer launcher.
            env = slicer.util.startupEnvironment()
            opener = shutil.which("xdg-open", path=env.get("PATH", os.defpath))
            if not opener:
                raise RuntimeError("xdg-open no disponible en el entorno del sistema")
            messages = []
            label = self.status
            def log(line):
                messages.append(str(line))
                if len(messages)>8:
                    del messages[0]
            def finished(code):
                if code != 0:
                    detail = " | ".join(messages)[-350:]
                    try:
                        label.text = f"No se abrió el visor (código {code}): {detail} | Archivo: {path}"
                    except RuntimeError:
                        pass
            qt.QApplication.clipboard().setText(str(path))
            self.status.text = "Abriendo revisión local. Ruta copiada: " + str(path)
            slicer.util.launchConsoleProcess(
                [opener, str(path)], useStartupEnvironment=True,
                blocking=False, logCallback=log, completedCallback=finished)
        except Exception as exc:
            self.status.text = "No se pudo abrir el navegador: " + str(exc) + " | " + str(path)

    def onVirtual(self):
        if self.analysis_dir and not self.analysis_running and self.virtualButton.enabled:
            self._open_local(self.analysis_dir/"virtual/navegacion.html")

    def onAnatomy(self):
        if self.analysis_dir and not self.analysis_running and self.anatomyButton.enabled:
            self._open_local(self.analysis_dir/"virtual/revision_anatomica.html")

    def onMaps(self):
        if self.analysis_dir and not self.analysis_running and self.mapsButton.enabled:
            self._open_local(self.analysis_dir/"virtual/mapas.html")

    def onAnalysisReview(self):
        if self.analysis_dir:
            review = self.analysis_dir/"review/revision.html"
            if review.is_file():
                self._open_local(review)

    def _removeResultNodes(self):
        for class_name in ("vtkMRMLModelNode","vtkMRMLSegmentationNode"):
            for node in slicer.util.getNodesByClass(class_name):
                if node.GetAttribute("KurimotoNavigator.ExperimentalResult") == "1":
                    slicer.mrmlScene.RemoveNode(node)

    def onShowModel(self):
        if self.analysis_running or self.analysis_dir is None:
            return
        label = None
        try:
            result = json.loads((self.analysis_dir/"pipeline.json").read_text(encoding="utf-8"))
            if result.get("status") != "completed":
                raise ValueError("No hay resultado completo.")
            volume = self.volumeSelector.currentNode()
            manifest = json.loads((self.last_case/"target.json").read_text(encoding="utf-8"))
            current_ras = self._get_point()
            if volume is None or current_ras is None or not np.allclose(current_ras,manifest["target_ras_mm"],atol=0.01):
                raise ValueError("La diana ya no coincide con el resultado.")
            self._removeResultNodes()
            label = slicer.util.loadLabelVolume(str(self.analysis_dir/result["mask"]), {"show":False})
            if label is None:
                raise ValueError("No se pudo cargar la máscara.")
            mats=[]
            for node in (volume,label):
                matrix=vtk.vtkMatrix4x4()
                node.GetIJKToRASMatrix(matrix)
                mats.append(np.array([[matrix.GetElement(i,j) for j in range(4)] for i in range(4)]))
            if label.GetImageData().GetDimensions() != volume.GetImageData().GetDimensions() or not np.allclose(mats[0],mats[1],atol=1e-3):
                raise ValueError("La geometría de máscara y TC no coincide.")
            seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode","Kurimoto - luz IA experimental")
            seg.SetAttribute("KurimotoNavigator.ExperimentalResult","1")
            seg.CreateDefaultDisplayNodes()
            seg.SetReferenceImageGeometryParameterFromVolumeNode(volume)
            slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(label,seg)
            for i in range(seg.GetSegmentation().GetNumberOfSegments()):
                segment=seg.GetSegmentation().GetNthSegment(i)
                segment.SetName("Luz predicha (ROI parcial)")
                segment.SetColor(0.18,0.82,0.85)
            seg.CreateClosedSurfaceRepresentation()
            seg.GetDisplayNode().SetOpacity3D(0.35)
            # Construct line directly in RAS from the verified JSON; no smoothing or invented distal segment.
            info=json.loads((self.analysis_dir/"centerline/centerline.json").read_text(encoding="utf-8"))
            points=vtk.vtkPoints()
            for xyz in info["path_ras_mm"]:
                points.InsertNextPoint(*xyz)
            line=vtk.vtkPolyLine()
            line.GetPointIds().SetNumberOfIds(points.GetNumberOfPoints())
            for i in range(points.GetNumberOfPoints()):line.GetPointIds().SetId(i,i)
            cells=vtk.vtkCellArray();cells.InsertNextCell(line)
            poly=vtk.vtkPolyData();poly.SetPoints(points);poly.SetLines(cells)
            model=slicer.modules.models.logic().AddModel(poly)
            model.SetName("Kurimoto - eje candidato NO validado")
            model.SetAttribute("KurimotoNavigator.ExperimentalResult","1")
            model.GetDisplayNode().SetColor(1.,0.64,0.12)
            model.GetDisplayNode().SetLineWidth(4)
            self.status.text = "Máscara parcial y eje experimental visibles; no existe conexión validada con la diana."
        except Exception as exc:
            self._removeResultNodes()
            self.status.text = "No se visualizó el modelo: "+str(exc)
        finally:
            if label is not None:
                slicer.mrmlScene.RemoveNode(label)

    def onSceneClose(self, *args):
        self._discard_seed_pending(remove=False)
        self.onStopAnalysis()
        self._normal_mouse()
        self._unobserve()
        self.target = None
        self.last_review = None
        self.last_case = None
        self.analysis_dir = None

    def cleanup(self):
        self._discard_seed_pending()
        self.onStopAnalysis()
        if hasattr(self,"setupTimer"): self.setupTimer.stop()
        if getattr(self,"setup_running",False) and self.setup_process is not None:
            self.setup_process.kill()
            self.setup_process.waitForFinished(2000)
        if hasattr(self, "analysisTimer"): self.analysisTimer.stop()
        if self.analysis_process is not None:
            self.analysis_process.waitForFinished(2000)
        self._normal_mouse()
        self._unobserve()
        if hasattr(self, "scene_observer"):
            slicer.mrmlScene.RemoveObserver(self.scene_observer)
