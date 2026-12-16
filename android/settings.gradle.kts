// settings.gradle.kts: the first file Gradle (Android's build tool) reads.
// It says where to download plugins/libraries from, and which modules exist.
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}
rootProject.name = "OpticalIFF"
include(":app") // our only module: the folder app/
