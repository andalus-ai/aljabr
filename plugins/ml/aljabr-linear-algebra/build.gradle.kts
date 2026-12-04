plugins {
<<<<<<< HEAD
    java
}

dependencies {
    implementation(project(":plugins:ml:aljabr-numerics"))
=======
    `java-library`
}

dependencies {
    // Tolerance is part of the public decomposition API. Export Numerics so
    // consumers of the linear-algebra artifact can compile against those
    // public signatures without declaring an otherwise hidden dependency.
    api(project(":plugins:ml:aljabr-numerics"))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    testImplementation("org.junit.jupiter:junit-jupiter")
}

tasks.test { useJUnitPlatform() }
