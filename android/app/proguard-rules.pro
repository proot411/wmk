# Watermark engine (wm-algorithm) is plain JVM code.
-keep class com.wmk.watermark.** { *; }

# WatermarkImage references java.awt / javax.imageio for its JVM-only file
# helpers; the app never calls them (it does its own Bitmap I/O), but the
# references still exist in the class file and R8 would otherwise warn.
-dontwarn java.awt.**
-dontwarn javax.imageio.**
-dontwarn java.awt.image.**
