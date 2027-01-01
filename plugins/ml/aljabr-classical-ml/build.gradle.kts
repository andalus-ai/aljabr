plugins {
    `java-library`
}

dependencies {
    api(project(":plugins:ml:aljabr-linear-algebra"))
    api(project(":engine:data:aljabr-dataframe"))
    api(project(":plugins:ml:aljabr-tensor"))
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
    testImplementation("org.junit.jupiter:junit-jupiter")
}

tasks.test {
    useJUnitPlatform()
    jvmArgs("--add-modules=jdk.incubator.vector")
}
