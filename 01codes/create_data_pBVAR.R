# create data

rm(list=ls())
graphics.off()

# ---- PACKAGES, SOURCE FILES & AUX FUNCTIONS ----
library(BVAR)
library(fbi)
library(dplyr)
library(tseries)
library(readxl)
library(tidyr)
library(zoo)

# SOURCE FILES 
source("01codes/aux_functions/transx.R")

# AUX FUNCTIONS
get_data <- function(vars, tcode, raw.data, tlags){
     # storage object
     data <- list()
     
     # transform variables
     for(vv in seq_along(vars)){
          ts <- transx(raw.data[,vars[vv]],tcode[vv],tlags)
          time <- raw.data$date
          if(any(tcode %in% c(2,3,5,6))){
               if(any(tcode%in%c(3,6))){
               ts <- ts[-c(1:(tlags*2))]
               time <- time[-c(1:(tlags*2))]
               } else if(any(tcode %in% c(2,5))){
               ts <- ts[-c(1:tlags)]
               time <- time[-c(1:(tlags))]
               }
          }
          data[[vars[vv]]] <- ts
     }
     # data_out <- apply(simplify2array(data,higher=F),2, function(x) (x-mean(x))/sd(x))
     data_out <- simplify2array(data, higher = F)#[,1,]
     
     # plot 
     ts.plot(data_out, col=1:length(vars))
     for(i in 1:length(vars)) ts.plot(data_out[,i],ylab=vars[i],main=paste0(vars[i],", tcode=",tcode[i]))
  
     # return data
     return(as.data.frame(cbind("time" = as.yearmon(time), data_out)))
}

# CREATE PATHS TO SAVE DATA
dir_src = "02inputs/data_source/"
dir_use = "02inputs/data_use/"; dir.create(dir_use, F)

# ---- LOAD FRED DATA ----
# set sample time
sample.start <- as.Date("1969-07-01")
sample.end <- as.Date("2023-12-01")

# FRED-MD data
fredmd.raw <- fredmd(file=paste0(dir_src, "fredmd_10-24.csv"),
                      date_start=sample.start, date_end = sample.end,
                      transform = F)
tlags <- 12 # for data differencing
p <- 12 # lags for stationarity tests

# MONETARY POLICY INSTRUMENT
# The SAME instrument the empirical application uses: the Miranda-Agrippino/Ricco
# FF4 instrument, extended by Degaspieri/Ricco (2021). Previously this was the
# Baumeister/Hamilton oil-market economic activity shock (BH2_demand_shocks.xlsx),
# which made the Monte Carlo's shock of interest a different object from the
# application's. The instrument is only available 1991m1-2015m12, so the joins
# below also align the calibration sample with the application's sample.
#
# The instrument is now ordered FIRST in each estimation dataset rather than held
# out as an exogenous regressor: the Monte Carlo identifies the shock internally,
# by a Cholesky factorization of the (M+1)-variable system with the proxy ordered
# first (Plagborg-Moller/Wolf). The impact vector is then chol(Sigma)[,1] and no
# separate loading is calibrated.
mp_shock <- read_xlsx(paste0(dir_src, "ff4_instruments_shared.xlsx")) %>%
     select(date, MPI_FF4) %>%
     mutate(time = as.numeric(as.yearmon(date, "%Ym%m"))) %>%
     select(time, MPI_FF4)

# ---- CREATE DATASETS FOR MAIN ANALYSIS ----
# ---- EXOGENOUS DATASET ----
exo <- c("M2REAL", "CUSR0000SAC", "CUMFNS", "CE16OV", "RPI",
          "CES3000000008", "HOUST", "GS10")
tcodeE <- c(4, 5, 1, 4, 4,
           5, 4, 1)
# the instrument now lives in the estimation datasets, so join on time only: the
# join is kept purely to restrict the sample to 1991m1-2015m12
data_exo <- get_data(exo, tcodeE, fredmd.raw, tlags) %>%
     inner_join(., mp_shock[,"time"], by = "time")
write.csv(data_exo, file = paste0(dir_use, "data_exo.csv"), row.names = F)

## ---- SMALL DATASET ----
# The small model is the empirical application's system (INDPRO, CPIAUCSL, GS1),
# so the Monte Carlo and Section 4 estimate the same variables in the same order.
# GS1 sits in position 3 in every model size, which keeps the policy variable at a
# fixed index as the system grows. Previously this was UNRATE/CPIAUCSL/FEDFUNDS,
# which shared only CPIAUCSL with the application and contained no GS1 at all.
small <- c("INDPRO", "CPIAUCSL", "GS1")
tcodeS <- c(4,5,1)
M <- length(small)

data_small <- get_data(small, tcodeS, fredmd.raw, tlags) %>%
     inner_join(., mp_shock, by = "time") %>%
     select(time, MPI_FF4, everything())

# CHECK STATIONARTIY
lapply(apply(data_small, 2, adf.test, k = p), function(x) x$p.value)
lapply(apply(apply(data_small, 2, diff), 2, adf.test, k = p), function(x) x$p.value)
# all are I(1)

# CHECK COINTEGRATION
# estimate aux regression
auxreg <- bvar(data = data_small[,small], lags = p)
res_small <- residuals(auxreg, "mean", conf_bands = 0)
plot.ts(res_small, col = 1:M)
lapply(apply(res_small, 2, adf.test, k = p), function(x) x$p.value)
# residuals are stationary; conclude that variables are cointegrated

plot.ts(data_small)
write.csv(data_small, file = paste0(dir_use, "data_small.csv"), row.names = F)

## ---- MEDIUM DATASET ----
# Adds a second activity measure and a second price measure; the commodity PPI is
# the standard remedy for the price puzzle in monetary policy VARs.
medium <- c(small, "UNRATE", "PPICMM")
tcodeM <- c(tcodeS,
            4,5)

data_medium <- get_data(medium, tcodeM, fredmd.raw, tlags) %>%
     inner_join(., mp_shock, by = "time") %>%
     select(time, MPI_FF4, everything())

# CHECK STATIONARTIY
lapply(apply(data_medium, 2, adf.test, k = p), function(x) x$p.value)
lapply(apply(apply(data_medium, 2, diff), 2, adf.test, k = p), function(x) x$p.value)
# all are I(1)

# CHECK COINTEGRATION
# estimate aux regression
auxreg <- bvar(data = data_medium[,medium], lags = p)
res_medium <- residuals(auxreg, "mean", conf_bands = 0)
plot.ts(res_medium)
lapply(apply(res_medium, 2, adf.test, k = p), function(x) x$p.value)
# residuals are stationary; conclude that variables are cointegrated

plot.ts(data_medium, col = 1:M)
write.csv(data_medium, file = paste0(dir_use, "data_medium.csv"), row.names = F)

## ---- LARGE DATASET ----
# Adds a financial block: equity prices and the Baa-fed funds spread, the FRED-MD
# counterpart of the excess bond premium in Miranda-Agrippino/Ricco (2021).
large <- c(medium, "S&P 500", "BAAFFM")
tcodeL <- c(tcodeM, 4, 1)

data_large <- get_data(large, tcodeL, fredmd.raw, tlags) %>%
     inner_join(., mp_shock, by = "time") %>%
     select(time, MPI_FF4, everything())

# CHECK STATIONARTIY
lapply(apply(data_large, 2, adf.test, k = p), function(x) x$p.value)
lapply(apply(apply(data_large, 2, diff), 2, adf.test, k = p), function(x) x$p.value)
# all are I(1)

# CHECK COINTEGRATION
# estimate aux regression
auxreg <- bvar(data = data_large[,large], lags = p)
res_large <- residuals(auxreg, "mean", conf_bands = 0)
ts.plot(res_large, col = 1:M)
lapply(apply(res_large, 2, adf.test, k = p), function(x) x$p.value)
# residuals are stationary; conclude that variables are cointegrated

plot.ts(data_large)
write.csv(data_large, file = paste0(dir_use, "data_large.csv"), row.names = F)
     
# ---- DATA APPENDIX ----
# ggplot2/reshape2/scales only fed the commented-out heatmap/time-series code
# below; don't load them (not in the pixi env).
# library(ggplot2)
# library(reshape2)
# library(scales)
library(dplyr)
library(kableExtra)

# create directories
app.dir <- "04appendix/"
dir.create(app.dir, T)
tab.dir <- paste0(app.dir,"tables_appendix/")
dir.create(tab.dir, T)
fig.dir <- paste0(app.dir,"figures_appendix/")
dir.create(fig.dir, T)

## ----- DATA TABLE -----
# the instrument is ordered first in every dataset but is not a FRED-MD series,
# so it gets its own row; the exogenous regressors are common to all model sizes
# and only enter the calibration of the Exo DGP
instr_info <- data.frame(
  fred = "--",
  description = "Monetary policy instrument \\citep{miranda-agrippino_ricco_2021_aejmacro, degaspieri_ricco_2021_wp}",
  tcode = 1)
endo_info <- describe_md(large) %>%
  select(.,c("fred","description")) %>%
  mutate(tcode = tcodeL)
exo_info <- describe_md(exo) %>%
  select(.,c("fred","description")) %>%
  mutate(tcode = tcodeE)

data_info <- bind_rows(instr_info, endo_info, exo_info) %>%
  mutate(# fbi's descriptions are truncated or have the apostrophe dropped for these
         description = case_when(
           fred == "PPICMM" ~ "PPI: Metals and metal products: Primary nonferrous metals",
           fred == "S&P 500" ~ "S&P's Common Stock Price Index: Composite",
           fred == "BAAFFM" ~ "Moody's Baa Corporate Bond Minus FEDFUNDS",
           TRUE ~ gsub(" : ", ": ", description)),
         Small = ifelse(fred%in%c("--",small,exo),"X",""),
         Medium = ifelse(fred%in%c("--",medium,exo),"X",""),
         Large = ifelse(fred%in%c("--",large,exo),"X",""),
         # replace & by \& such that tables aren't messed up
         # needs to be at the end such that X assignment works
         fred = gsub("&", "\\\\&", fred),
         description = gsub("&", "\\\\&", description),) %>%
  rename("FRED-MD Code" = "fred",
         "Variable" = "description",
         "Transformation" = "tcode")

data_info %>%
  kbl(
    caption = "Variables used in the small, medium and large datasets for DGP calibration alongside their FRED-MD codes and transformations. The monetary policy instrument is ordered first in every dataset. The exogenous regressors are common to all model sizes and enter only the calibration of the Exo DGP. All series span January 1991 to December 2015, the period for which the instrument is available. Transformation codes refer to the following: 1 = level, 4 = log-level, 5 = 12-month log difference (year-on-year growth rate); logs are multiplied by 100.",
    label = "data_app",  # kableExtra prepends "tab:" -> \label{tab:data_app}
    position = "!tb",
    format = "latex",
    align = c("l","c",rep("c",4)),
    row.names = F,
    # col.names = T,
    booktabs = T,
    escape = F,
    linesep = ""
  ) %>%
  pack_rows("Endogenous variables", 1, 1 + length(large), escape = F) %>%
  pack_rows("Exogenous regressors (Exo DGP)", 2 + length(large), nrow(data_info), escape = F) %>%
  sub("\\\\toprule", "\\\\toprule\\\\toprule", .) %>%
  sub("\\\\bottomrule", "\\\\bottomrule\\\\bottomrule", .) %>%
  # wrap the long descriptions so the table fits the text width
  sub("\\\\begin\\{tabular\\}\\[t\\]\\{lccccc\\}",
      "\\\\setlength{\\\\tabcolsep}{4pt}\n\\\\begin{tabular}[t]{lp{4.9cm}cccc}", .) %>%
#   landscape() %>%
  save_kable(file=paste0(tab.dir,"data_app.tex"))

# # ## ----- VARIABLES OVER TIME -----
# # time <- seq(from = as.Date(rownames(data_large)[1]),
# #             to = as.Date(rownames(data_large)[nrow(data_large)]),
# #             by = "1 months")
# # vrbl <- "UNRATE"
# # for(vrbl in large){
# #   pdf(paste0(fig.dir, vrbl,".pdf"),
# #       width = 8, height = 6)  ## Device with dimensions of A4 paper
# #   # par(omi = rep(.5, 4))                      ## 1/2 inch outer margins
# #   plot(x = time,
# #        y = data_large[,vrbl],
# #        type = "l",
# #        xaxt = "n", ylab = vrbl, xlab = ""
# #   )
# #   axis(1, at = pretty(time), labels = as.yearmon(pretty(time)))
# #   # add grid
# #   grid(nx = NULL, ny = NULL,
# #        lty = 2,      # Grid line type
# #        col = rgb(0,0,0,.33), # Grid line color
# #        lwd = 1)      # Grid line width
# #   # plot NBER recession dates
# #   rect(xleft = as.Date("1969-12-01"), xright = as.Date("1970-11-01"),
# #        ybottom = par("usr")[3], ytop = par("usr")[4], col = rgb(0,0,.8,alpha=.2), border = NA)
# #   rect(xleft = as.Date("1973-11-01"), xright = as.Date("1975-03-01"),
# #        ybottom = par("usr")[3], ytop = par("usr")[4], col = rgb(0,0,.8,alpha=.2), border = NA)
# #   rect(xleft = as.Date("1980-01-01"), xright = as.Date("1980-07-01"),
# #        ybottom = par("usr")[3], ytop = par("usr")[4], col = rgb(0,0,.8,alpha=.2), border = NA)
# #   rect(xleft = as.Date("1981-07-01"), xright = as.Date("1982-11-01"),
# #        ybottom = par("usr")[3], ytop = par("usr")[4], col = rgb(0,0,.8,alpha=.2), border = NA)
# #   rect(xleft = as.Date("1990-07-01"), xright = as.Date("1991-03-01"),
# #        ybottom = par("usr")[3], ytop = par("usr")[4], col = rgb(0,0,.8,alpha=.2), border = NA)
# #   # DOTCOM BUBBLE
# #   rect(xleft = as.Date("2001-03-01"), xright = as.Date("2001-11-01"),
# #        ybottom = par("usr")[3], ytop = par("usr")[4], col = rgb(0,0,.8,alpha=.2), border = NA)
# #   # GFC
# #   rect(xleft = as.Date("2007-12-01"), xright = as.Date("2009-06-01"),
# #        ybottom = par("usr")[3], ytop = par("usr")[4], col = rgb(0,0,.8,alpha=.2), border = NA)
# #   # COVID
# #   rect(xleft = as.Date("2020-02-01"), xright = as.Date("2020-04-01"),
# #        ybottom = par("usr")[3], ytop = par("usr")[4], col = rgb(0,0,.8,alpha=.2), border = NA)
# #   dev.off()
# # }

# ## ----- HEATMAP OF CORRELATIONS -----
# corr_data <- round(cor(data_large),2)

# # Assuming corr_data is your correlation matrix
# # Convert correlation matrix into a format suitable for ggplot
# melted_corr <- melt(corr_data)

# # Create the heatmap
# # melted_corr %>%
# #   rename(expression(\rho))
# ggplot(melted_corr, aes(Var1, Var2, fill = value)) +
#   geom_tile() +
#   scale_fill_gradientn(colors = colorRampPalette(c("darkred","white","darkgreen"))(200), 
#                        values = rescale(seq(-1,1,0.01)),
#                        limits = c(-1, 1),
#                        name = NULL) +
#   # theme_minimal() +
#   # scale_fill_continuous(name = expression("\rho")) +
#   theme(axis.text.x = element_text(angle = 45, vjust = 1, 
#                                    hjust = 1)) +
#   coord_fixed() +
#   labs(x = '', y = '')
# ggsave(filename = paste0(app.dir,"corr_plot.png"),
#        width = 7, height = 8)

# # extract correlations greater than .93 in absolute value
# hist(corr_data[!lower.tri(corr_data, diag = T)], breaks = seq(-1,1,length.out=200))
