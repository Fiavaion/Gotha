"""Plain-language, translated messages for the error codes of `GothaError`."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QMessageBox, QWidget


def message(code: str) -> str:
    """What happened and what the person can do, in the current language."""
    messages = {
        "ffmpeg_missing": QCoreApplication.translate("Errors", "FFmpeg is not installed, so video cannot be read. Install FFmpeg, then try again."),
        "h264_encoder_missing": QCoreApplication.translate("Errors",
            "This FFmpeg cannot write H.264 video. Install a full FFmpeg build, then try again."
        ),
        "source_not_found": QCoreApplication.translate("Errors", "The video file could not be found. Check that it has not been moved or deleted."),
        "probe_failed": QCoreApplication.translate("Errors", "The video file could not be read. It may be damaged or not a video. Try another file."),
        "no_video_stream": QCoreApplication.translate("Errors", "The file has no video in it. Choose a file that contains video."),
        "proxy_failed": QCoreApplication.translate("Errors",
            "The video could not be converted for use in Gotha. Try another file, or re-export the clip from "
            "the camera."
        ),
        "camera_exists": QCoreApplication.translate("Errors", "This camera has already been added to the take."),
        "camera_not_found": QCoreApplication.translate("Errors", "The take has no video from that camera. Import a video first."),
        "take_exists": QCoreApplication.translate("Errors", "A take already exists in that folder. Choose another folder."),
        "take_not_found": QCoreApplication.translate("Errors", "No take was found in that folder. Choose a folder that contains a take.json file."),
        "take_invalid": QCoreApplication.translate("Errors", "The take file is damaged and cannot be read. Restore it from a backup."),
        "take_version_unsupported": QCoreApplication.translate("Errors",
            "This take was made with a different version of Gotha. Update Gotha to open it."
        ),
        "library_unwritable": QCoreApplication.translate("Errors",
            "The takes folder cannot be written to. Check that it exists and that you have permission to "
            "save files in it."
        ),
        "video_unreadable": QCoreApplication.translate("Errors",
            "The video of this take cannot be opened. Check that the take folder has not been changed or moved."
        ),
        "keypoints_unreadable": QCoreApplication.translate("Errors",
            "The keypoints of this take cannot be read. Use Take > Find keypoints to create them again."
        ),
        "licence_not_accepted": QCoreApplication.translate("Errors", "The model licence has not been accepted. Accept it, then try again."),
        "model_missing": QCoreApplication.translate("Errors", "A model file is not installed. Run the step again from the Take menu to download it."),
        "model_unknown": QCoreApplication.translate("Errors", "Gotha does not know that model. Reinstall Gotha."),
        "model_unsupported": QCoreApplication.translate("Errors", "The installed model is not the one Gotha expects. Download the model again."),
        "manifest_invalid": QCoreApplication.translate("Errors", "The list of models is damaged. Reinstall Gotha."),
        "model_download_failed": QCoreApplication.translate("Errors",
            "A model could not be downloaded. Check your internet connection, then try again."
        ),
        "model_hash_mismatch": QCoreApplication.translate("Errors",
            "A downloaded model file was not the expected file, so it was deleted. Try again later."
        ),
        "solve_missing": QCoreApplication.translate("Errors", "This take has not been solved yet, so there is nothing to export. Solve the take first, then export it."),
        "solve_invalid": QCoreApplication.translate("Errors", "The solve data of this take is damaged. Solve the take again, then export it."),
        "unreal_missing": QCoreApplication.translate("Errors", "Unreal Engine 5.8 was not found. Install it with the Epic Games Launcher, then try again."),
        "unreal_failed": QCoreApplication.translate("Errors", "Unreal Engine could not read the MetaHuman skeleton. Check that the MetaHuman plugin is installed, then try again."),
        "keypoints_missing": QCoreApplication.translate("Errors", "This take has no keypoints yet, so it cannot be solved. Use Take > Find keypoints first, then solve the take."),
        "performer_not_found": QCoreApplication.translate("Errors", "No person was found in the video, so there is nothing to solve. Use a clip in which the performer can be seen."),
        "gpu_required": QCoreApplication.translate("Errors", "Solving needs an NVIDIA graphics card with CUDA, and none was found. Update the graphics driver, or solve on a computer that has such a card."),
        "gpu_out_of_memory": QCoreApplication.translate("Errors", "The graphics card ran out of memory during the solve. Close other programs that use the graphics card, then try again."),
        "model_access_denied": QCoreApplication.translate("Errors", "Hugging Face refused to download the model. Request access on the model page named in the details, wait for approval, then try again."),
        "model_token_missing": QCoreApplication.translate("Errors", "This model needs a Hugging Face access token. Request access on the model page named in the details, sign in to Hugging Face, then try again."),
    }
    return messages.get(code) or QCoreApplication.translate("Errors", "Something went wrong. The details below may help.")


def build_error_box(parent: QWidget | None, code: str, detail: str) -> QMessageBox:
    """A message box with the translated message and the English detail in a collapsible area."""
    box = QMessageBox(QMessageBox.Icon.Critical, QCoreApplication.translate("Errors", "Gotha"), message(code), parent=parent)
    box.setDetailedText(detail)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.button(QMessageBox.StandardButton.Ok).setText(QCoreApplication.translate("Errors", "OK"))
    box.setAccessibleName(QCoreApplication.translate("Errors", "Error"))
    return box


def show_error(parent: QWidget | None, code: str, detail: str) -> None:
    build_error_box(parent, code, detail).exec()
