# create data set to replicate empirical application in Miranda-Agrippino/Ricco (AEJ Macro 2021)
# author: tobias scheckel

rm(list=ls())
graphics.off()

# ---- LIBRARIES, SOURCE FILES, AUX FUNCTIONS ----
# LIBRARIES
library(readxl)
library(dplyr)
library(zoo)
library(fbi)

# SOURCE FILES 
source("01codes/aux_functions/transx.R")

# ---- DATA WRANGLING ----
source.dir <- "02inputs/data_source/"

mp_instr_extd.raw <- read_xlsx(paste0(source.dir, "ff4_instruments_shared.xlsx"))

# EXTENDED MA/R DATA
mp_instr_extd <- mp_instr_extd.raw %>%
  mutate(.data = ., 
         date = as.yearmon(date, "%Ym%m")
  ) %>%
  select(date, MPI_FF4)

# FRED DATA
fredmd.raw <- read.csv(paste0(source.dir, "fredmd_10-24.csv"))[-1,]
fredmd.descr <- fredmd_description

fredmd <- fredmd.raw %>%
  mutate(date = as.yearmon(as.Date(sasdate, format = "%m/%d/%Y")),
         INDPRO = transx(INDPRO, 4),
         CPIAUCSL = transx(CPIAUCSL, 5, 12)
         ) %>%
  select(date, INDPRO, CPIAUCSL, GS1)

data_irf_mp_mar <- inner_join(fredmd, mp_instr_extd, by = "date")
plot.ts(data_irf_mp_mar)

for (i in 1:ncol(data_irf_mp_mar)){
  adf <- tseries::adf.test(data_irf_mp_mar[,i], k = 12)
  p.v <- adf$p.value
  alt <- adf$alternative
  print(paste("ADF test for variable ", colnames(data_irf_mp_mar)[i], ": p-value = ", p.v, " (alternative: ", alt,")"))
}

# save data set
write.csv(data_irf_mp_mar, "02inputs/data_use/data_irf-mp-mar.csv", row.names = F)
